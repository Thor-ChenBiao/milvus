// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "StructExtremaNode.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <numeric>
#include <set>
#include <unordered_map>

#include "common/Array.h"
#include "common/FieldData.h"
#include "common/Schema.h"
#include "common/StructElementOffsets.h"
#include "exec/QueryContext.h"
#include "exec/StructScan.h"
#include "exec/expression/Utils.h"
#include "exec/operator/query-agg/FilteredExtremum.h"
#include "segcore/Utils.h"

namespace milvus::exec {
namespace {

// A PK may have several visible rows. Keep only its best contribution.
template <typename T, bool Maximum>
class RankedKeys {
    using Entry = std::pair<T, int64_t>;
    using Entries = std::set<Entry>;

 public:
    explicit RankedKeys(size_t limit) : limit_(limit) {
    }

    void
    Offer(int64_t key, T score) {
        const Entry candidate{Maximum ? -score : score, key};
        if (entries_.size() == limit_ && !(candidate < *entries_.rbegin())) {
            return;
        }
        auto prev = by_key_.find(key);
        if (prev != by_key_.end()) {
            if (!(candidate < *prev->second)) {
                return;
            }
            entries_.erase(prev->second);
        }
        by_key_[key] = entries_.insert(candidate).first;
        if (entries_.size() > limit_) {
            auto worst = std::prev(entries_.end());
            by_key_.erase(worst->second);
            entries_.erase(worst);
        }
    }

    RowVectorPtr
    Finish(DataType type) const {
        if (entries_.empty()) {
            return nullptr;
        }
        ColumnVectorPtr keys =
            std::make_shared<ColumnVector>(DataType::INT64, entries_.size());
        ColumnVectorPtr values =
            std::make_shared<ColumnVector>(type, entries_.size());
        size_t i = 0;
        for (auto [rank, pk] : entries_) {
            keys->SetValueAt<int64_t>(i, pk);
            values->SetValueAt<T>(i, Maximum ? -rank : rank);
            ++i;
        }
        return std::make_shared<RowVector>(
            std::vector<VectorPtr>{keys, values});
    }

 private:
    size_t limit_;
    Entries entries_;
    std::unordered_map<int64_t, typename Entries::iterator> by_key_;
};

template <typename T, bool Maximum>
RowVectorPtr
RankElements(QueryContext* ctx,
             const plan::StructExtremaNode& node,
             const StructScan* scan,
             const TargetBitmapView& excluded,
             DataType type) {
    auto snap = ctx->get_read_snapshot();
    const auto* seg = ctx->get_segment();
    auto* op = ctx->get_op_context();
    auto offsets = (node.range_ || scan)
                       ? ctx->get_struct_element_offsets(node.value_)
                       : ctx->get_struct_element_offsets();
    std::optional<FilteredExtremum<T, Maximum>> fused;
    if (node.range_) {
        fused.emplace(*node.range_);
    }
    const auto id = node.value_;
    const auto* col = snap ? snap->GetColumn(id) : nullptr;
    AssertInfo(offsets && ctx->get_active_count() <= offsets->GetRowCount() &&
                   (!snap || col),
               "missing column or offsets for extrema");
    const int64_t rows = ctx->get_active_count();
    constexpr int64_t batch = 8192;
    RankedKeys<T, Maximum> best(node.limit_);
    std::vector<int64_t> indices(batch);

    for (int64_t first = 0; first < rows;) {
        checkCancellation(ctx);
        auto [chunk, pos] = snap ? snap->get_chunk_by_offset(id, first, op)
                                 : seg->get_chunk_by_offset(id, first, op);
        int64_t size = snap ? snap->chunk_size(id, chunk, op)
                            : seg->chunk_size(id, chunk, op);
        const int64_t n = std::min({batch, rows - first, size - pos});
        AssertInfo(pos >= 0 && n > 0, "invalid array chunk position");
        std::iota(indices.begin(), indices.begin() + n, first);
        TargetBitmap valid(n);
        auto keys = bulk_script_field_data(op,
                                           node.key_,
                                           DataType::INT64,
                                           indices.data(),
                                           n,
                                           seg,
                                           valid,
                                           snap);
        const auto* ids = static_cast<const int64_t*>(keys->Data());

        if (scan) {
            scan->Visit(op,
                        first,
                        first + n,
                        [&](int64_t row, const StructScan::Row& values) {
                            if (!excluded[row]) {
                                element::Extrema<T> state;
                                values.Reduce(state);
                                if (state.found) {
                                    best.Offer(
                                        ids[row - first],
                                        Maximum ? state.high : state.low);
                                }
                            }
                            return true;
                        });
            first += n;
            continue;
        }

        auto consume = [&](const ArrayView* arrays, ValidityView validity) {
            for (int64_t r = 0; r < n; ++r) {
                if ((validity && !validity[r]) ||
                    (fused && excluded[first + r])) {
                    continue;
                }
                auto [begin, end] = offsets->ElementIDRangeOfRow(first + r);
                if (begin == end || !offsets->IsRowValid(first + r)) {
                    continue;
                }
                const auto& array = arrays[r];
                AssertInfo((fused || end <= excluded.size()) &&
                               end - begin == array.length(),
                           "inconsistent struct element range");
                if (fused) {
                    auto score = fused->Reduce(array.data(), array.length());
                    if (score) {
                        best.Offer(ids[r], *score);
                    }
                    continue;
                }
                const auto bits = excluded.view(begin, end - begin);
                auto hit = bits.find_first(false);
                if (!hit) {
                    continue;
                }
                const T initial = array.get_data_unchecked<T>(*hit);
                T score =
                    Maximum
                        ? std::max(std::numeric_limits<T>::lowest(), initial)
                        : std::min(std::numeric_limits<T>::max(), initial);
                if (bits.size() > 64 && bits.count() > bits.size() * 7 / 8) {
                    while ((hit = bits.find_next(*hit, false))) {
                        const auto val = array.get_data_unchecked<T>(*hit);
                        score = Maximum ? std::max(score, val)
                                        : std::min(score, val);
                    }
                } else {
                    for (size_t j = *hit + 1; j < bits.size(); ++j) {
                        if (!bits[j]) {
                            const auto val = array.get_data_unchecked<T>(j);
                            score = Maximum ? std::max(score, val)
                                            : std::min(score, val);
                        }
                    }
                }
                best.Offer(ids[r], score);
            }
        };
        if (seg->type() == SegmentType::Sealed) {
            const auto span = std::make_pair(pos, n);
            auto pin = col ? col->ArrayViews(op, chunk, span)
                           : seg->chunk_view<ArrayView>(op, id, chunk, span);
            const auto& [arrays, validity] = pin.get();
            AssertInfo(arrays.size() == static_cast<size_t>(n),
                       "short array batch");
            consume(arrays.data(), validity);
        } else {
            auto pin = seg->chunk_data<ArrayView>(op, id, chunk);
            auto data = pin.get();
            consume(data.data() + pos, data.validity().Subview(pos));
        }
        first += n;
    }
    return best.Finish(type);
}

}  // namespace

RowVectorPtr
PhyStructExtremaNode::GetOutput() {
    if (finished_ || !input_) {
        return nullptr;
    }
    finished_ = true;
    auto* ctx = operator_context_->get_exec_context()->get_query_context();
    const bool documents = node_->range_ || scan_;
    if (!documents && !ctx->bitset_is_element_level()) {
        // ElementFilterBitsNode emits a document mask for all-empty arrays.
        AssertInfo(ctx->get_active_element_count() == 0,
                   "expected element bitmap");
        return nullptr;
    }
    auto input = GetColumnVector(input_);
    TargetBitmapView mask(input->GetRawData(), input->size());
    const auto bits =
        documents ? ctx->get_active_count() : ctx->get_active_element_count();
    AssertInfo((!documents || !ctx->bitset_is_element_level()) && bits >= 0 &&
                   mask.size() == static_cast<size_t>(bits),
               "invalid ordered extrema selection");
    auto type = (*ctx->get_schema_snapshot())[node_->value_].get_element_type();
    if (type == DataType::FLOAT) {
        return node_->maximum_ ? RankElements<float, true>(
                                     ctx, *node_, scan_.get(), mask, type)
                               : RankElements<float, false>(
                                     ctx, *node_, scan_.get(), mask, type);
    }
    AssertInfo(type == DataType::DOUBLE, "expected floating point element");
    return node_->maximum_ ? RankElements<double, true>(
                                 ctx, *node_, scan_.get(), mask, type)
                           : RankElements<double, false>(
                                 ctx, *node_, scan_.get(), mask, type);
}

}  // namespace milvus::exec
