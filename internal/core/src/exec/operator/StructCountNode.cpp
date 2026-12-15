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
    static histogram::Cache cache(128U << 20);
    histogram::Cache::Key key{
        column, offsets, field_.get(), static_cast<size_t>(rows)};
    auto summary = cache.Find(key);
    auto scan = [&](int64_t first, bool build, auto&& add, auto&& end_row) {
        auto* op = ctx->get_op_context();
        while (first < rows) {
            checkCancellation(ctx);
            auto [chunk, pos] = snap->get_chunk_by_offset(field_, first, op);
            const int64_t size = snap->chunk_size(field_, chunk, op);
            const auto n = std::min<int64_t>({2048, rows - first, size - pos});
            AssertInfo(pos >= 0 && n > 0, "invalid array chunk position");
            if (!build) {
                int64_t j = 0;
                while (j < n && excluded[first + j]) {
                    ++j;
                }
                if (j == n) {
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
                if (!build && excluded[row]) {
                    continue;
                }
                if (offsets->IsRowValid(row) && (!validity || validity[j])) {
                    const auto& values = arrays[j];
                    const auto [start, end] = offsets->ElementIDRangeOfRow(row);
                    AssertInfo(end - start == values.length(),
                               "invalid label count");
                    for (int32_t k = 0; k < end - start; ++k) {
                        if (!add(values.get_data_unchecked<std::string_view>(
                                k))) {
                            return false;
                        }
                    }
                }
                if (!end_row()) {
                    return false;
                }
            }
            first += n;
        }
        return true;
    };

    // Only admit dense scans of repeated values. Never store partial rows.
    if (!summary && selected * 4 >= rows && rows <= 524288 &&
        offsets->GetTotalElementCount() >= 16 * rows) {
        histogram::Builder builder(rows);
        if (scan(
                0,
                true,
                [&](std::string_view value) { return builder.Add(value); },
                [&]() { return builder.EndRow(); })) {
            summary = builder.Finish();
            if (summary) {
                cache.Insert(key, summary);
                tracer::AddEvent("StructCount: build");
                static std::atomic_flag logged_build = ATOMIC_FLAG_INIT;
                if (!logged_build.test_and_set(std::memory_order_relaxed)) {
                    LOG_INFO(
                        "StructCount: first build rows={} entries={} bytes={}",
                        rows,
                        summary->entries.size(),
                        summary->Bytes());
                }
            }
        }
        if (!summary) {
            // This prefix belongs to this request only. Never publish a partial segment.
            summary = builder.TakeCompletedRows();
        }
    } else if (summary) {
        tracer::AddEvent("StructCount: reuse");
        static std::atomic_flag logged_reuse = ATOMIC_FLAG_INIT;
        if (!logged_reuse.test_and_set(std::memory_order_relaxed)) {
            LOG_INFO("StructCount: first reuse");
        }
    }
    histogram::Dictionary dict;
    std::vector<int64_t> counts;
    int64_t completed = 0;
    if (summary) {
        completed = static_cast<int64_t>(summary->ends.size());
        std::vector<int64_t> partial(summary->keys.size());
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
    scan(
        completed,
        false,
        [&](std::string_view value) {
            const auto code = dict.Intern(value);
            if (code == counts.size()) {
                CheckGroupCount(static_cast<int64_t>(code) + 1, limit);
                counts.push_back(0);
            }
            ++counts[code];
            return true;
        },
        []() { return true; });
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
