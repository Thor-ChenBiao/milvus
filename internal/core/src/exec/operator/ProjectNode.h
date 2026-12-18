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

#pragma once
#include <optional>

#include "Operator.h"
#include "exec/operator/ElementBatch.h"
#include "plan/PlanNode.h"

namespace milvus {
namespace exec {
class QueryContext;
class StructScan;

std::shared_ptr<Operator>
TryFuseStruct(std::vector<std::shared_ptr<Operator>>& operators,
              DriverContext* ctx,
              const std::vector<std::shared_ptr<const plan::PlanNode>>& nodes,
              size_t& index);

struct StructProjection {
    std::shared_ptr<const StructScan> scan;
    bool extrema_only{false};
};

class PhyProjectNode : public Operator {
 public:
    PhyProjectNode(int32_t operator_id,
                   DriverContext* ctx,
                   const std::shared_ptr<const plan::ProjectNode>& projectNode,
                   StructProjection projection = {});

    bool
    IsFilter() const override {
        return false;
    }

    bool
    NeedInput() const override {
        return !input_;
    }

    void
    AddInput(RowVectorPtr& input) override;

    RowVectorPtr
    GetOutput() override;

    bool
    IsFinished() override {
        return is_finished_ || (no_more_input_ && !input_);
    }

    BlockingReason
    IsBlocked(ContinueFuture* /* unused */) override {
        return BlockingReason::kNotBlocked;
    }

    std::string
    ToString() const override {
        return "Project Operator";
    }

 private:
    RowVectorPtr
    ProjectElements(const TargetBitmapView& mask);

    template <typename T>
    ColumnVectorPtr
    ProjectSelected(const TargetBitmapView& excluded,
                    DataType type,
                    std::vector<ElementRun>& runs);

    StructProjection projection_;
    std::optional<FieldId> element_field_;
    ElementCursor cursor_;
    const segcore::SegmentInternalInterface* segment_;
    bool is_finished_{false};
    const std::vector<FieldId> fields_to_project_;
    QueryContext* query_context_;
    OpContext* op_context_;
};
}  // namespace exec
}  // namespace milvus
