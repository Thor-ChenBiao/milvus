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

#include "exec/operator/Operator.h"
#include "plan/StructExtremaNode.h"

namespace milvus::exec {
class StructScan;
class PhyStructExtremaNode final : public Operator {
 public:
    PhyStructExtremaNode(int32_t id,
                         DriverContext* ctx,
                         std::shared_ptr<const plan::StructExtremaNode> node,
                         std::shared_ptr<const StructScan> scan = nullptr)
        : Operator(
              ctx, node->output_type(), id, node->id(), "StructExtremaTopK"),
          node_(std::move(node)),
          scan_(std::move(scan)) {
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
    RowVectorPtr
    GetOutput() override;
    BlockingReason
    IsBlocked(ContinueFuture*) override {
        return BlockingReason::kNotBlocked;
    }
    std::string
    ToString() const override {
        return node_->ToString();
    }

 private:
    std::shared_ptr<const plan::StructExtremaNode> node_;
    std::shared_ptr<const StructScan> scan_;
    bool finished_{false};
};
}  // namespace milvus::exec
