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

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <optional>
#include <variant>
#include "common/Array.h"
#include "exec/ElementMask.h"
#include "expr/ITypeExpr.h"
#include "segcore/SegmentInterface.h"

namespace milvus::exec {

// A driver-local specialization. The logical plan and its fallback predicates
// remain intact; an unsupported conjunct rejects the entire specialization.
class StructScan {
 public:
    static std::shared_ptr<const StructScan>
    TryCreate(const segcore::SegmentReadSnapshot* snapshot,
              const segcore::SegmentInternalInterface* segment,
              const std::string& parent,
              const expr::TypedExprPtr& predicate,
              std::optional<FieldId> value = std::nullopt);

    // An indexed string condition stays in the standard bitset operator.
    const expr::TypedExprPtr&
    IndexFilter() const {
        return index_filter_;
    }

    bool
    HasPredicate() const {
        return index_filter_ || !conditions_.empty();
    }

    struct Row {
        const StructScan& scan;
        const ArrayView* const* arrays;
        int length;
        const TargetBitmapView* excluded;
        int64_t begin;

        uint64_t
        Select(int start, int count) const;

        bool
        Any() const;

        template <typename T>
        void
        Reduce(element::Extrema<T>& state) const {
            const auto* data = static_cast<const char*>(arrays[0]->data());
            for (int i = 0; i < length;) {
                const int n = std::min(element::kBlock, length - i);
                state.Add(data + sizeof(T) * i, n, Select(i, n));
                i += n;
            }
        }
    };

    // All column pins are held for the duration of the callback, including
    // when siblings have different physical chunk boundaries.
    void
    Visit(OpContext* op,
          int64_t first,
          int64_t end,
          const TargetBitmapView* selection,
          const std::function<bool(int64_t, const Row&)>& consume) const;

 private:
    using Strings = std::vector<std::string>;
    using Test =
        std::variant<element::Bounds<float>, element::Bounds<double>, Strings>;
    struct Condition {
        size_t column;
        Test test;
    };

    bool
    Bind(const expr::TypedExprPtr& expr,
         bool aggregate,
         const std::string& parent,
         const segcore::SegmentInternalInterface* segment);

    static constexpr size_t kMaxColumns = 4;
    const segcore::SegmentReadSnapshot* snapshot_{};
    std::vector<FieldId> fields_;
    std::vector<Condition> conditions_;
    expr::TypedExprPtr index_filter_;
};

}  // namespace milvus::exec
