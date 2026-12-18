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

#include "ProjectNode.h"

#include <algorithm>
#include <type_traits>

#include "common/Array.h"
#include "common/ArrayValue.h"
#include "common/Schema.h"
#include "exec/QueryContext.h"
#include "exec/StructScan.h"
#include "exec/expression/Utils.h"
#include "segcore/Utils.h"

namespace milvus::exec {
namespace {

constexpr int32_t kBatchElements = 32768;

template <typename Rows>
void
AppendElements(const Rows& row,
               const ElementRun& run,
               DataType type,
               ColumnVector& output,
               size_t& dst) {
    const auto length = [&] {
        if constexpr (std::is_same_v<Rows, ArrayView>) {
            return row.length();
        } else {
            return row.size();
        }
    }();
    AssertInfo(static_cast<size_t>(run.start) + run.count <=
                   static_cast<size_t>(length),
               "inconsistent sibling array length");
    auto append = [&]<typename T>() {
        for (int32_t j = run.start; j < run.start + run.count; ++j, ++dst) {
            bool valid;
            if constexpr (std::is_same_v<Rows, ArrayView>) {
                valid = row.is_element_valid(j);
            } else {
                valid = row.is_valid(j);
            }
            if (!valid) {
                output.nullAt(dst);
            } else {
                output.SetValueAt<T>(dst,
                                     row.template get_data_unchecked<T>(j));
            }
        }
    };
    switch (type) {
        case DataType::BOOL:
            return append.template operator()<bool>();
        case DataType::INT8:
            return append.template operator()<int8_t>();
        case DataType::INT16:
            return append.template operator()<int16_t>();
        case DataType::INT32:
            return append.template operator()<int32_t>();
        case DataType::INT64:
            return append.template operator()<int64_t>();
        case DataType::FLOAT:
            return append.template operator()<float>();
        case DataType::DOUBLE:
            return append.template operator()<double>();
        case DataType::VARCHAR:
        case DataType::STRING:
            return append.template operator()<std::string>();
        default:
            ThrowInfo(
                Unsupported, "unsupported aggregate element type {}", type);
    }
}

ColumnVectorPtr
ReadElements(QueryContext* ctx,
             const FieldMeta& field,
             const std::vector<ElementRun>& runs,
             size_t count) {
    const auto id = field.get_id();
    const auto type = field.get_element_type();
    auto result = std::make_shared<ColumnVector>(type, count);
    auto snap = ctx->get_read_snapshot();
    const auto* seg = ctx->get_segment();
    auto* op = ctx->get_op_context();
    const auto* col = snap ? snap->GetColumn(id) : nullptr;
    AssertInfo(!snap || col, "aggregate field {} is not loaded", id.get());
    size_t dst = 0;
    for (size_t i = 0; i < runs.size();) {
        int64_t first = runs[i].row;
        auto [chunk, pos] = snap ? snap->get_chunk_by_offset(id, first, op)
                                 : seg->get_chunk_by_offset(id, first, op);
        int64_t size = snap ? snap->chunk_size(id, chunk, op)
                            : seg->chunk_size(id, chunk, op);
        AssertInfo(pos >= 0 && pos < size, "invalid aggregate chunk offset");
        int64_t end = std::min(first + size - pos, runs.back().row + 1);
        const auto span = std::make_pair(pos, end - first);
        auto consume = [&](const auto* rows, ValidityView validity) {
            for (; i < runs.size() && runs[i].row < end; ++i) {
                const auto& run = runs[i];
                auto row = run.row - first;
                if (validity && !validity[row]) {
                    for (int32_t j = 0; j < run.count; ++j) {
                        result->nullAt(dst++);
                    }
                    continue;
                }
                AppendElements(rows[row], run, type, *result, dst);
            }
        };
        if (field.is_native_list_array()) {
            auto pin =
                col ? col->ArrayValueViews(op, chunk, span)
                    : seg->chunk_view<ArrayValueView>(op, id, chunk, span);
            const auto& [rows, validity] = pin.get();
            AssertInfo(rows.size() == static_cast<size_t>(span.second),
                       "short ARRAY batch");
            consume(rows.data(), validity);
        } else if (seg->type() == SegmentType::Sealed) {
            auto pin = col ? col->ArrayViews(op, chunk, span)
                           : seg->chunk_view<ArrayView>(op, id, chunk, span);
            const auto& [rows, validity] = pin.get();
            AssertInfo(rows.size() == static_cast<size_t>(span.second),
                       "short ARRAY batch");
            consume(rows.data(), validity);
        } else {
            auto pin = seg->chunk_data<ArrayView>(op, id, chunk);
            auto data = pin.get();
            consume(data.data() + pos, data.validity().Subview(pos));
        }
    }
    AssertInfo(dst == count, "aggregate projection size mismatch");
    return result;
}

}  // namespace

// MIN and MAX can consume per-row extrema. For non-idempotent aggregates
// preserve the exact element order and batch boundaries of ProjectElements.
template <typename T>
ColumnVectorPtr
PhyProjectNode::ProjectSelected(const TargetBitmapView& excluded,
                                DataType type,
                                std::vector<ElementRun>& runs) {
    std::vector<T> output;
    output.reserve(kBatchElements);
    const bool grouped = fields_to_project_.size() > 1;
    auto emit = [&](const element::Extrema<T>& state) {
        if (!state.found) {
            return;
        }
        if (state.low > state.high) {
            output.push_back(std::numeric_limits<T>::quiet_NaN());
        } else {
            output.push_back(state.low);
            output.push_back(state.high);
        }
    };
    element::Extrema<T> global;
    const int64_t rows = query_context_->get_active_count();
    const auto start = cursor_;
    cursor_ = {rows, 0};
    checkCancellation(query_context_);
    projection_.scan->Visit(
        op_context_,
        start.row,
        rows,
        &excluded,
        [&](int64_t row, const StructScan::Row& values) {
            const auto before = output.size();
            int pos = row == start.row ? start.index : 0;
            if (projection_.extrema_only) {
                if (!grouped) {
                    values.Reduce(global);
                    return true;
                }
                element::Extrema<T> state;
                values.Reduce(state);
                emit(state);
                pos = values.length;
            } else {
                auto* data = static_cast<const char*>(values.arrays[0]->data());
                while (pos < values.length && output.size() < kBatchElements) {
                    const int n = std::min(
                        {element::kBlock,
                         values.length - pos,
                         kBatchElements - static_cast<int>(output.size())});
                    element::ForSelected(values.Select(pos, n), [&](int i) {
                        output.push_back(
                            element::LoadOne<T>(data + sizeof(T) * (pos + i)));
                    });
                    pos += n;
                }
            }
            if (grouped && output.size() != before) {
                runs.push_back(
                    {row, 0, static_cast<int32_t>(output.size() - before)});
            }
            if (output.size() + (projection_.extrema_only ? 1 : 0) >=
                kBatchElements) {
                cursor_ = pos == values.length ? ElementCursor{row + 1, 0}
                                               : ElementCursor{row, pos};
                return false;
            }
            return true;
        });
    emit(global);
    if (output.empty()) {
        return nullptr;
    }
    auto column = std::make_shared<ColumnVector>(type, output.size());
    for (size_t i = 0; i < output.size(); ++i) {
        column->template SetValueAt<T>(i, output[i]);
    }
    return column;
}

RowVectorPtr
PhyProjectNode::ProjectElements(const TargetBitmapView& mask) {
    const auto schema = query_context_->get_schema_snapshot();
    const auto id = *element_field_;
    auto offsets = query_context_->get_struct_element_offsets(id);
    AssertInfo(
        offsets != nullptr, "missing StructArray offsets for {}", id.get());
    const bool filtered = query_context_->bitset_is_element_level();
    const auto parent = GetStructNameForArrayField((*schema)[id]);
    AssertInfo(
        parent && (!filtered || query_context_->get_struct_name() == *parent),
        "aggregate and filter must use the same StructArray");
    const auto rows = query_context_->get_active_count();
    const auto bits =
        filtered ? query_context_->get_active_element_count() : rows;
    AssertInfo(rows >= 0 && rows <= offsets->GetRowCount() && bits >= 0 &&
                   mask.size() == static_cast<size_t>(bits),
               "invalid selection for StructArray projection");
    std::vector<ElementRun> runs;
    ColumnVectorPtr selected;
    int64_t count = 0;
    if (projection_.scan && !projection_.scan->HasPredicate() &&
        cursor_.row == 0 && rows > 0 &&
        element::PreferGather(rows - static_cast<int64_t>(mask.count()),
                              rows,
                              offsets->GetRowCount(),
                              offsets->GetTotalElementCount())) {
        projection_.scan.reset();
    }
    if (projection_.scan) {
        if (projection_.scan->IndexFilter() && !filtered) {
            AssertInfo(query_context_->get_active_element_count() == 0,
                       "missing index selection");
            is_finished_ = true;
            return nullptr;
        }
        AssertInfo(
            filtered == static_cast<bool>(projection_.scan->IndexFilter()),
            "unexpected selection level");
        const auto type = (*schema)[id].get_element_type();
        selected = type == DataType::FLOAT
                       ? ProjectSelected<float>(mask, type, runs)
                       : ProjectSelected<double>(mask, type, runs);
        count = selected ? selected->size() : 0;
    } else {
        count = cursor_.Next(
            *offsets, mask, filtered, rows, kBatchElements, runs, [&] {
                checkCancellation(query_context_);
            });
    }
    is_finished_ = cursor_.row == rows;
    if (count == 0) {
        return nullptr;
    }

    std::vector<VectorPtr> columns;
    std::vector<int64_t> parents;
    for (auto fid : fields_to_project_) {
        const auto& field = (*schema)[fid];
        if (auto name = GetStructNameForArrayField(field)) {
            AssertInfo(name == parent, "cannot combine unrelated StructArrays");
            columns.push_back(
                selected ? selected
                         : ReadElements(query_context_, field, runs, count));
        } else {
            if (parents.empty()) {
                parents.reserve(count);
                for (const auto& run : runs) {
                    parents.insert(parents.end(), run.count, run.row);
                }
            }
            TargetBitmap valid(count);
            auto data =
                bulk_script_field_data(op_context_,
                                       fid,
                                       field.get_data_type(),
                                       parents.data(),
                                       count,
                                       segment_,
                                       valid,
                                       query_context_->get_read_snapshot());
            auto nulls = count - valid.count();
            columns.push_back(std::make_shared<ColumnVector>(
                std::move(data), std::move(valid), nulls));
        }
    }
    return std::make_shared<RowVector>(std::move(columns));
}

}  // namespace milvus::exec
