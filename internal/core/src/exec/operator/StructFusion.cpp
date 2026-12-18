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

#include "exec/operator/ProjectNode.h"

#include "common/Schema.h"
#include "exec/Driver.h"
#include "exec/QueryContext.h"
#include "exec/StructScan.h"
#include "exec/Task.h"
#include "exec/operator/StructExtremaNode.h"
#include "exec/operator/ElementFilterBitsNode.h"

namespace milvus::exec {

std::shared_ptr<Operator>
TryFuseStruct(std::vector<std::shared_ptr<Operator>>& operators,
              DriverContext* ctx,
              const std::vector<std::shared_ptr<const plan::PlanNode>>& nodes,
              size_t& index) {
    const auto* filter =
        dynamic_cast<const plan::ElementFilterBitsNode*>(nodes[index].get());
    const auto pos = index + (filter ? 1 : 0);
    if (pos >= nodes.size()) {
        return nullptr;
    }
    const auto& target = nodes[pos];
    if (target->sources().size() != 1 ||
        (filter && target->sources().front().get() != filter) ||
        nodes[index]->sources().size() != 1 ||
        !dynamic_cast<const plan::MvccNode*>(
            nodes[index]->sources().front().get())) {
        return nullptr;
    }
    if (!dynamic_cast<const plan::StructExtremaNode*>(target.get()) &&
        !dynamic_cast<const plan::ProjectNode*>(target.get())) {
        return nullptr;
    }
    auto query = ctx->task_->query_context();
    if (!query || !query->get_read_snapshot()) {
        return nullptr;
    }
    auto bind = [&](FieldId field_id, const std::string& name) {
        auto scan =
            StructScan::TryCreate(query->get_read_snapshot().get(),
                                  query->get_segment(),
                                  name,
                                  filter ? filter->element_filter() : nullptr,
                                  field_id);
        if (scan && scan->IndexFilter()) {
            auto indexed = std::make_shared<plan::ElementFilterBitsNode>(
                filter->id(), scan->IndexFilter(), name, filter->sources());
            operators.push_back(std::make_shared<PhyElementFilterBitsNode>(
                operators.size(), ctx, indexed));
        }
        return scan;
    };
    if (auto rank =
            std::dynamic_pointer_cast<const plan::StructExtremaNode>(target)) {
        if (filter && !rank->range_) {
            if (auto scan = bind(rank->value_, filter->struct_name())) {
                index = pos;
                return std::make_shared<PhyStructExtremaNode>(
                    operators.size(), ctx, rank, std::move(scan));
            }
        }
        return nullptr;
    }
    auto project = std::dynamic_pointer_cast<const plan::ProjectNode>(target);
    if (!project || pos + 1 >= nodes.size()) {
        return nullptr;
    }
    auto* agg =
        dynamic_cast<const plan::AggregationNode*>(nodes[pos + 1].get());
    if (!agg || agg->sources().size() != 1 ||
        agg->sources().front() != project || agg->aggregates().empty()) {
        return nullptr;
    }

    // Only scalar parent keys and a single numeric element column. Never
    // collapse an array when another aggregate needs the element multiplicity.
    const auto& fields = project->FieldsToProject();
    const auto keys = agg->GroupingKeys().size();
    if (fields.size() != keys + 1) {
        return nullptr;
    }
    auto schema = query->get_schema_snapshot();
    for (size_t i = 0; i < keys; ++i) {
        if (!schema->has_field(fields[i]) ||
            GetStructNameForArrayField((*schema)[fields[i]])) {
            return nullptr;
        }
    }
    auto value = fields.back();
    if (!schema->has_field(value)) {
        return nullptr;
    }
    const auto& field = (*schema)[value];
    auto parent = GetStructNameForArrayField(field);
    if (!parent || (filter && *parent != filter->struct_name()) ||
        project->output_type()->column_type(keys) != field.get_element_type()) {
        return nullptr;
    }
    bool extrema = true;
    for (const auto& a : agg->aggregates()) {
        const auto& name = a.call_->fun_name();
        if (name != "min" && name != "max") {
            if (name != "count" && name != "sum" && name != "avg") {
                return nullptr;
            }
            extrema = false;
        }
    }
    if (!filter && !extrema) {
        return nullptr;
    }
    auto scan = bind(value, *parent);
    if (!scan) {
        return nullptr;
    }
    index = pos;
    return std::make_shared<PhyProjectNode>(
        operators.size(),
        ctx,
        project,
        StructProjection{std::move(scan), extrema});
}
}  // namespace milvus::exec
