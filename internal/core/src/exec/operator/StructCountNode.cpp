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

#include "StructCountNode.h"

#include <algorithm>
#include <atomic>
#include <limits>

#include "cachinglayer/Manager.h"
#include "common/Array.h"
#include "common/FieldData.h"
#include "common/Schema.h"
#include "common/StructElementOffsets.h"
#include "common/Tracer.h"
#include "exec/Driver.h"
#include "exec/QueryContext.h"
#include "exec/Task.h"
#include "exec/expression/Utils.h"
#include "exec/operator/query-agg/RowHistogramCache.h"
#include "log/Log.h"
#include "segcore/SegcoreConfig.h"
#include "segcore/Utils.h"

namespace milvus::exec {
namespace {

class HistogramMemory final : public histogram::Memory {
 public:
    HistogramMemory() : manager_(cachinglayer::Manager::GetInstance()) {
    }
    bool
    Reserve(size_t bytes) override {
        return manager_.ReserveLoadingResourceWithTimeout(
            Usage(bytes), std::chrono::milliseconds(0));
    }
    void
    Release(size_t bytes) override {
        manager_.ReleaseLoadingResource(Usage(bytes));
    }
    void
    Charge(size_t bytes) override {
        manager_.ChargeLoadedResource(Usage(bytes));
    }
    void
    Refund(size_t bytes) override {
        manager_.RefundLoadedResource(Usage(bytes));
    }

 private:
    static cachinglayer::ResourceUsage
    Usage(size_t bytes) {
        return cachinglayer::ResourceUsage(static_cast<int64_t>(bytes), 0);
    }
    cachinglayer::Manager& manager_;
};

template <histogram::Cache::Path path>
void
TracePath(const char* event) {
    tracer::AddEvent(event);
    static std::atomic_flag first = ATOMIC_FLAG_INIT;
    if (!first.test_and_set(std::memory_order_relaxed)) {
        LOG_INFO("{} (first occurrence)", event);
    }
}

void
CheckGroupCount(int64_t groups, int64_t limit) {
    if (groups > limit) {
        ThrowInfo(UnexpectedError,
                  "GROUP BY produced too many groups ({}). Add filters or "
                  "increase common.groupBy.maxGroups (current: {})",
                  groups,
                  limit);
    }
}

RowVectorPtr
FinishCounts(const std::deque<std::string>& keys,
             const std::vector<int64_t>& counts,
             int64_t limit) {
    const auto n = std::count_if(
        counts.begin(), counts.end(), [](int64_t count) { return count != 0; });
    if (!n) {
        return nullptr;
    }
    CheckGroupCount(n, limit);
    auto labels = std::make_shared<ColumnVector>(DataType::VARCHAR, n);
    auto values = std::make_shared<ColumnVector>(DataType::INT64, n);
    size_t dst = 0;
    for (size_t i = 0; i < counts.size(); ++i) {
        if (counts[i]) {
            labels->SetValueAt<std::string>(dst, keys[i]);
            values->SetValueAt<int64_t>(dst++, counts[i]);
        }
    }
    return std::make_shared<RowVector>(std::vector<VectorPtr>{labels, values});
}

class PhyStructCountNode final : public Operator {
 public:
    PhyStructCountNode(int32_t id,
                       DriverContext* ctx,
                       const plan::AggregationNode& agg,
                       FieldId field)
        : Operator(ctx, agg.output_type(), id, agg.id(), "StructCount"),
          field_(field) {
    }

    void
    AddInput(RowVectorPtr& input) override {
        input_ = std::move(input);
    }
    bool
    NeedInput() const override {
        return !input_ && !finished_;
    }
    bool
    IsFinished() override {
        return finished_ || (no_more_input_ && !input_);
    }
    bool
    IsFilter() const override {
        return false;
    }
    BlockingReason
    IsBlocked(ContinueFuture*) override {
        return BlockingReason::kNotBlocked;
    }
    std::string
    ToString() const override {
        return "StructCount";
    }
    RowVectorPtr
    GetOutput() override;

 private:
    FieldId field_;
    bool finished_{false};
};

RowVectorPtr
PhyStructCountNode::GetOutput() {
    if (finished_ || !input_) {
        return nullptr;
    }
    finished_ = true;
    auto* ctx = operator_context_->get_exec_context()->get_query_context();
    const int64_t rows = ctx->get_active_count();
    auto input = GetColumnVector(input_);
    AssertInfo(!ctx->bitset_is_element_level() && input->size() == rows,
               "expected parent selection in StructCount");
    TargetBitmapView excluded(input->GetRawData(), input->size());
    const int64_t selected = rows - excluded.count();
    if (!selected) {
        return nullptr;
    }

    auto snap = ctx->get_read_snapshot();
    auto column = snap->GetDataScanResources(field_);
    auto offsets = ctx->get_struct_element_offsets(field_);
    AssertInfo(column && offsets && rows <= offsets->GetRowCount(),
               "missing sealed StructArray column or mapping");
    const auto limit =
        segcore::SegcoreConfig::default_config().get_max_group_by_groups();
    static histogram::Cache cache(128U << 20,
                                  std::make_shared<HistogramMemory>());
    histogram::Cache::Key key{
        column, offsets, field_.get(), static_cast<size_t>(rows)};
    auto scan = [&]<bool visible_only>(
                    int64_t first, int64_t last, auto&& visit) {
        auto* op = ctx->get_op_context();
        const auto valid = [&](int64_t row, const ArrayView& values) {
            if (!offsets->IsRowValid(row)) {
                return visit(nullptr);
            }
            const auto [start, end] = offsets->ElementIDRangeOfRow(row);
            AssertInfo(end - start == values.length(), "invalid label count");
            return visit(&values);
        };
        while (first < last) {
            checkCancellation(ctx);
            auto [chunk, pos] = snap->get_chunk_by_offset(field_, first, op);
            const int64_t size = snap->chunk_size(field_, chunk, op);
            const auto n = std::min<int64_t>({2048, last - first, size - pos});
            AssertInfo(pos >= 0 && n > 0, "invalid array chunk position");
            if constexpr (visible_only) {
                // Sparse scans should not construct views for thousands of excluded rows.
                if (selected * 4 <= rows &&
                    pos + n <= std::numeric_limits<int32_t>::max()) {
                    FixedVector<int32_t> hits;
                    hits.reserve(n);
                    for (int64_t j = 0; j < n; ++j) {
                        if (!excluded[first + j]) {
                            hits.push_back(static_cast<int32_t>(pos + j));
                        }
                    }
                    if (!hits.empty()) {
                        auto pin = column->ArrayViewsByOffsets(op, chunk, hits);
                        const auto& [arrays, validity] = pin.get();
                        AssertInfo(arrays.size() == hits.size() &&
                                       validity.size() == hits.size(),
                                   "short array gather");
                        for (size_t j = 0; j < hits.size(); ++j) {
                            if (validity[j] &&
                                !valid(first + hits[j] - pos, arrays[j])) {
                                return false;
                            }
                        }
                    }
                    first += n;
                    continue;
                }
            }
            auto pin = column->ArrayViews(op, chunk, std::make_pair(pos, n));
            const auto& [arrays, validity] = pin.get();
            AssertInfo(arrays.size() == static_cast<size_t>(n),
                       "short array chunk");
            for (int64_t j = 0; j < n; ++j) {
                auto row = first + j;
                if constexpr (visible_only) {
                    if (excluded[row]) {
                        continue;
                    }
                }
                if (!(validity && !validity[j] ? visit(nullptr)
                                               : valid(row, arrays[j]))) {
                    return false;
                }
            }
            first += n;
        }
        return true;
    };

    const bool candidate =
        rows <= 524288 && offsets->GetTotalElementCount() >= 16 * rows;
    using Path = histogram::Cache::Path;
    auto build = [&]() -> histogram::Cache::Build {
        auto collect = [&](int64_t first,
                           int64_t last,
                           histogram::Builder& builder,
                           bool sample) {
            return scan.template
            operator()<false>(first, last, [&](const ArrayView* values) {
                if (values) {
                    const int32_t stride =
                        sample ? 1 + std::max(0, values->length() - 1) / 256
                               : 1;
                    for (int64_t k = 0; k < values->length(); k += stride) {
                        if (!builder.Add(
                                values->get_data_unchecked<std::string_view>(
                                    k))) {
                            return false;
                        }
                    }
                }
                return builder.EndRow();
            });
        };
        if (!histogram::WorthBuilding(
                rows,
                [&](int64_t begin, int64_t end, histogram::Builder& sample) {
                    return collect(begin, end, sample, true);
                })) {
            return {nullptr, false};
        }
        histogram::Builder builder(rows);
        if (collect(0, rows, builder, false)) {
            if (auto complete = builder.Finish()) {
                return {std::move(complete), true};
            }
        }
        return {builder.TakeCompletedRows(), false};
    };

    auto [summary, path] = candidate
                               ? cache.Get(key,
                                           selected * 4 >= rows,
                                           build,
                                           [&]() { checkCancellation(ctx); })
                               : histogram::Cache::Result{nullptr, Path::Scan};
    switch (path) {
        case Path::Built: {
            tracer::AddEvent("StructCount: build");
            static std::atomic_flag first = ATOMIC_FLAG_INIT;
            if (!first.test_and_set(std::memory_order_relaxed)) {
                LOG_INFO("StructCount: first build rows={} entries={} bytes={}",
                         rows,
                         summary->entries.size(),
                         summary->Bytes());
            }
            break;
        }
        case Path::Hit:
            TracePath<Path::Hit>("StructCount: reuse");
            break;
        case Path::Joined:
            TracePath<Path::Joined>("StructCount: joined");
            break;
        case Path::Rejected:
            TracePath<Path::Rejected>("StructCount: rejected");
            break;
        case Path::Skip:
            TracePath<Path::Skip>("StructCount: skip rejected");
            break;
        case Path::Pressure:
            TracePath<Path::Pressure>("StructCount: no budget");
            break;
        case Path::Scan:
            break;
    }
    std::vector<int64_t> partial;
    int64_t completed = 0;
    if (summary) {
        completed = static_cast<int64_t>(summary->ends.size());
        partial.resize(summary->keys.size());
        for (int64_t i = 0; i < completed; ++i) {
            if (i % 2048 == 0) {
                checkCancellation(ctx);
            }
            if (!excluded[i]) {
                summary->AddRow(i, partial);
            }
        }
        if (completed == rows) {
            return FinishCounts(summary->keys, partial, limit);
        }
    }
    histogram::Dictionary dict;
    std::vector<int64_t> counts;
    if (summary) {
        for (size_t i = 0; i < partial.size(); ++i) {
            if (partial[i]) {
                dict.Intern(summary->keys[i]);
                counts.push_back(partial[i]);
            }
        }
        CheckGroupCount(static_cast<int64_t>(counts.size()), limit);
    }

    // Sparse filters or too many distinct labels: count visible values once.
    tracer::AddEvent("StructCount: scan");
    static std::atomic_flag logged_scan = ATOMIC_FLAG_INIT;
    if (!logged_scan.test_and_set(std::memory_order_relaxed)) {
        LOG_INFO("StructCount: first scan");
    }
    scan.template operator()<true>(
        completed, rows, [&](const ArrayView* values) {
            if (values) {
                for (int32_t i = 0; i < values->length(); ++i) {
                    const auto code = dict.Intern(
                        values->get_data_unchecked<std::string_view>(i));
                    if (code == counts.size()) {
                        CheckGroupCount(static_cast<int64_t>(code) + 1, limit);
                        counts.push_back(0);
                    }
                    ++counts[code];
                }
            }
            return true;
        });
    return FinishCounts(dict.keys, counts, limit);
}
}  // namespace

std::shared_ptr<Operator>
TryFuseStructCount(int32_t id,
                   DriverContext* ctx,
                   const plan::ProjectNode& project,
                   const std::shared_ptr<const plan::PlanNode>& next) {
    auto agg = std::dynamic_pointer_cast<const plan::AggregationNode>(next);
    if (!agg || agg->sources().size() != 1 ||
        agg->sources().front().get() != &project ||
        agg->GroupingKeys().size() != 1 || agg->aggregates().size() != 1 ||
        project.FieldsToProject().size() != 1 ||
        project.sources().size() != 1 ||
        !std::dynamic_pointer_cast<const plan::MvccNode>(
            project.sources().front())) {
        return nullptr;
    }
    const auto& call = agg->aggregates().front().call_;
    if (call->fun_name() != "count" || !call->inputs().empty()) {
        return nullptr;
    }
    auto query = ctx->task_->query_context();
    if (!query || !query->get_read_snapshot() ||
        query->get_segment()->type() != SegmentType::Sealed) {
        return nullptr;
    }
    const auto id_field = project.FieldsToProject().front();
    auto schema = query->get_schema_snapshot();
    if (!schema->has_field(id_field)) {
        return nullptr;
    }
    const auto& field = (*schema)[id_field];
    if (field.get_data_type() != DataType::ARRAY ||
        field.is_native_list_array() || field.is_nullable() ||
        field.get_element_type() != DataType::VARCHAR ||
        !GetStructNameForArrayField(field).has_value() ||
        project.output_type()->column_type(0) != DataType::VARCHAR) {
        return nullptr;
    }
    return std::make_shared<PhyStructCountNode>(id, ctx, *agg, id_field);
}
}  // namespace milvus::exec
