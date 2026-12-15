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

#include "plan/PlanNode.h"
#include "exec/operator/query-agg/FilteredExtremum.h"

namespace milvus::plan {

// A single primary-key group and an extremum ordered best first.
class StructExtremaNode final : public PlanNode {
 public:
    StructExtremaNode(const PlanNodeId& id,
                      RowTypePtr output,
                      const std::vector<PlanNodePtr>& inputs,
                      FieldId key,
                      FieldId value,
                      bool maximum,
                      int64_t limit,
                      std::optional<exec::ElementRange> range)
        : PlanNode(id),
          key_(key),
          value_(value),
          maximum_(maximum),
          limit_(limit),
          range_(range),
          output_(std::move(output)),
          inputs_(inputs) {
    }

    RowTypePtr
    output_type() const override {
        return output_;
    }
    const std::vector<PlanNodePtr>&
    sources() const override {
        return inputs_;
    }
    std::string_view
    name() const override {
        return "StructExtremaTopK";
    }
    std::string
    ToString() const override {
        return fmt::format("StructExtremaTopK({}, {}, {}, {})",
                           key_.get(),
                           value_.get(),
                           maximum_ ? "max" : "min",
                           limit_);
    }
    const FieldId key_;
    const FieldId value_;
    const bool maximum_;
    const int64_t limit_;
    const std::optional<exec::ElementRange> range_;

 private:
    const RowTypePtr output_;
    const std::vector<PlanNodePtr> inputs_;
};

}  // namespace milvus::plan
