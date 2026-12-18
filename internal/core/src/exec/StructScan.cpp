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

#include "exec/StructScan.h"

#include "common/Schema.h"
#include "common/StructElementOffsets.h"

namespace milvus::exec {
namespace {
bool
Scannable(const FieldMeta& field, const std::string& parent) {
    return field.get_data_type() == DataType::ARRAY &&
           !field.is_native_list_array() && !field.is_element_nullable() &&
           GetStructNameForArrayField(field) == parent;
}
}  // namespace

std::shared_ptr<const StructScan>
StructScan::TryCreate(const segcore::SegmentReadSnapshot* snapshot,
                      const segcore::SegmentInternalInterface* segment,
                      const std::string& parent,
                      const expr::TypedExprPtr& predicate,
                      std::optional<FieldId> value) {
    if (!snapshot || !segment || segment->type() != SegmentType::Sealed) {
        return nullptr;
    }
    auto scan = std::make_shared<StructScan>();
    scan->snapshot_ = snapshot;
    if (value) {
        const auto schema = snapshot->get_schema_snapshot();
        if (!schema->has_field(*value)) {
            return nullptr;
        }
        const auto& field = (*schema)[*value];
        if (!Scannable(field, parent) ||
            (field.get_element_type() != DataType::FLOAT &&
             field.get_element_type() != DataType::DOUBLE)) {
            return nullptr;
        }
        scan->fields_.push_back(*value);
    }
    if (predicate &&
        !scan->Bind(predicate, value.has_value(), parent, segment)) {
        return nullptr;
    }
    // Apply SIMD comparisons before visiting variable-width strings.
    std::stable_partition(scan->conditions_.begin(),
                          scan->conditions_.end(),
                          [](const Condition& c) {
                              return !std::holds_alternative<Strings>(c.test);
                          });
    for (auto id : scan->fields_) {
        if (!snapshot->GetColumn(id) ||
            !snapshot->GetStructElementOffsets(id)) {
            return nullptr;
        }
    }
    return scan->fields_.empty() ? nullptr : scan;
}

bool
StructScan::Bind(const expr::TypedExprPtr& predicate,
                 bool aggregate,
                 const std::string& parent,
                 const segcore::SegmentInternalInterface* segment) {
    namespace pb = proto::plan;
    if (auto* both =
            dynamic_cast<const expr::LogicalBinaryExpr*>(predicate.get())) {
        return both->op_type_ == expr::LogicalBinaryExpr::OpType::And &&
               both->inputs().size() == 2 &&
               Bind(both->inputs().front(), aggregate, parent, segment) &&
               Bind(both->inputs().back(), aggregate, parent, segment);
    }
    auto* single =
        dynamic_cast<const expr::UnaryRangeFilterExpr*>(predicate.get());
    auto* range =
        dynamic_cast<const expr::BinaryRangeFilterExpr*>(predicate.get());
    auto* terms = dynamic_cast<const expr::TermFilterExpr*>(predicate.get());
    if (!single && !range && !terms) {
        return false;
    }
    const auto& col = single  ? single->column_
                      : range ? range->column_
                              : terms->column_;
    const auto id = col.field_id_;
    const auto schema = snapshot_->get_schema_snapshot();
    if (!col.element_level_ || !col.nested_path_.empty() ||
        !schema->has_field(id) || !Scannable((*schema)[id], parent) ||
        col.element_type_ != (*schema)[id].get_element_type() ||
        (!aggregate && segment->HasIndex(id)) ||
        (single && !single->extra_values_.empty())) {
        return false;
    }
    if (col.element_type_ == DataType::VARCHAR && segment->HasIndex(id)) {
        // Keep indexed comparisons intact. Only split AND: a false numeric
        // conjunct must exclude the same element as the string condition.
        if (!aggregate || (!(single && single->op_type_ == pb::Equal) &&
                           !(terms && !terms->is_in_field_))) {
            return false;
        }
        index_filter_ = index_filter_
                            ? std::make_shared<expr::LogicalBinaryExpr>(
                                  expr::LogicalBinaryExpr::OpType::And,
                                  index_filter_,
                                  predicate)
                            : predicate;
        return true;
    }
    const auto slot = static_cast<size_t>(
        std::find(fields_.begin(), fields_.end(), id) - fields_.begin());
    if (slot == fields_.size()) {
        if (slot >= kMaxColumns) {
            return false;
        }
        fields_.push_back(id);
    }
    if (col.element_type_ == DataType::VARCHAR) {
        Strings keys;
        if (single && single->op_type_ == pb::Equal &&
            single->val_.has_string_val()) {
            keys.push_back(single->val_.string_val());
        } else if (terms && !terms->is_in_field_ && !terms->vals_.empty() &&
                   terms->vals_.size() <= 8) {
            for (const auto& term : terms->vals_) {
                if (!term.has_string_val()) {
                    return false;
                }
                keys.push_back(term.string_val());
            }
        } else {
            return false;
        }
        conditions_.push_back({slot, std::move(keys)});
        return true;
    }
    if (terms) {
        return false;
    }
    auto bind_range = [&]<typename T>() {
        auto it = std::find_if(conditions_.begin(),
                               conditions_.end(),
                               [&](const auto& c) { return c.column == slot; });
        if (it == conditions_.end()) {
            conditions_.push_back({slot, element::Bounds<T>{}});
            it = std::prev(conditions_.end());
        }
        auto& bounds = std::get<element::Bounds<T>>(it->test);
        auto apply = [&](const pb::GenericValue& literal, pb::OpType op) {
            if (!literal.has_float_val() ||
                !std::isfinite(literal.float_val()) ||
                std::abs(literal.float_val()) > std::numeric_limits<T>::max()) {
                return false;
            }
            auto x = static_cast<T>(literal.float_val());
            switch (op) {
                case pb::GreaterThan:
                case pb::GreaterEqual:
                    bounds.Lower(x, op == pb::GreaterEqual);
                    return true;
                case pb::LessThan:
                case pb::LessEqual:
                    bounds.Upper(x, op == pb::LessEqual);
                    return true;
                default:
                    return false;
            }
        };
        return single ? apply(single->val_, single->op_type_)
                      : apply(range->lower_val_,
                              range->lower_inclusive_ ? pb::GreaterEqual
                                                      : pb::GreaterThan) &&
                            apply(range->upper_val_,
                                  range->upper_inclusive_ ? pb::LessEqual
                                                          : pb::LessThan);
    };
    if (col.element_type_ == DataType::FLOAT) {
        return bind_range.template operator()<float>();
    }
    return col.element_type_ == DataType::DOUBLE &&
           bind_range.template operator()<double>();
}

uint64_t
StructScan::Row::Select(int start, int count) const {
    auto bits = element::LowBits(count);
    if (excluded) {
        bits &= ~excluded->read(begin + start, count);
        if (!bits) {
            return 0;
        }
    }
    for (const auto& c : scan.conditions_) {
        const auto& a = *arrays[c.column];
        if (auto* keys = std::get_if<Strings>(&c.test)) {
            auto candidates = bits;
            bits = 0;
            element::ForSelected(candidates, [&](int i) {
                const auto s =
                    a.get_data_unchecked<std::string_view>(start + i);
                if (std::find(keys->begin(), keys->end(), s) != keys->end()) {
                    bits |= uint64_t{1} << i;
                }
            });
        } else {
            auto* data = static_cast<const char*>(a.data());
            if (auto* test = std::get_if<element::Bounds<float>>(&c.test)) {
                bits &= test->Select(data + sizeof(float) * start, count);
            } else {
                bits &= std::get<element::Bounds<double>>(c.test).Select(
                    data + sizeof(double) * start, count);
            }
        }
        if (!bits) {
            break;
        }
    }
    return bits;
}

bool
StructScan::Row::Any() const {
    for (int i = 0; i < length;) {
        const int n = std::min(element::kBlock, length - i);
        if (Select(i, n)) {
            return true;
        }
        i += n;
    }
    return false;
}

void
StructScan::Visit(
    OpContext* op,
    int64_t first,
    int64_t end,
    const TargetBitmapView* selection,
    const std::function<bool(int64_t, const Row&)>& consume) const {
    using Pin = PinWrapper<std::pair<std::vector<ArrayView>, ValidityView>>;
    std::array<std::pair<int64_t, int64_t>, kMaxColumns> chunks;
    std::array<const ArrayView*, kMaxColumns> arrays{};
    std::vector<Pin> pins;
    pins.reserve(fields_.size());
    auto offsets = snapshot_->GetStructElementOffsets(fields_.front());
    AssertInfo(0 <= first && first <= end && end <= offsets->GetRowCount(),
               "invalid struct scan range");
    const auto* element_mask = index_filter_ ? selection : nullptr;
    AssertInfo(!index_filter_ || element_mask, "missing element selection");
    while (first < end) {
        if (op && op->cancellation_token.isCancellationRequested()) {
            throw folly::FutureCancellation();
        }
        auto n = std::min<int64_t>(8192, end - first);
        for (size_t i = 0; i < fields_.size(); ++i) {
            auto id = fields_[i];
            chunks[i] = snapshot_->get_chunk_by_offset(id, first, op);
            const auto [chunk, pos] = chunks[i];
            auto size = snapshot_->chunk_size(id, chunk, op);
            AssertInfo(pos >= 0 && pos < size, "invalid column chunk offset");
            n = std::min(n, size - pos);
        }
        pins.clear();
        for (size_t i = 0; i < fields_.size(); ++i) {
            const auto [chunk, pos] = chunks[i];
            auto* col = snapshot_->GetColumn(fields_[i]);
            pins.push_back(col->ArrayViews(op, chunk, std::make_pair(pos, n)));
            AssertInfo(pins.back().get().first.size() == static_cast<size_t>(n),
                       "short array batch");
        }
        for (int64_t j = 0; j < n; ++j) {
            auto row = first + j;
            if ((selection && !element_mask && (*selection)[row]) ||
                !offsets->IsRowValid(row)) {
                continue;
            }
            const auto [begin, stop] = offsets->ElementIDRangeOfRow(row);
            if (begin == stop) {
                continue;
            }
            bool valid = true;
            for (size_t i = 0; i < pins.size(); ++i) {
                const auto& [values, validity] = pins[i].get();
                if (validity && !validity[j]) {
                    valid = false;
                    break;
                }
                arrays[i] = &values[j];
                AssertInfo(values[j].length() == stop - begin,
                           "mismatched struct column lengths");
            }
            if (valid && !consume(row,
                                  Row{*this,
                                      arrays.data(),
                                      arrays[0]->length(),
                                      element_mask,
                                      begin})) {
                return;
            }
        }
        first += n;
    }
}
}  // namespace milvus::exec
