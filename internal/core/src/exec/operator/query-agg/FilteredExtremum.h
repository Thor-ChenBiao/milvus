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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <optional>
#include <xsimd/xsimd.hpp>

#include "plan/ElementRange.h"

namespace milvus::exec {

// A bounded interval guarantees that neither infinity can be an answer.
// Reject unordered values exactly as the two ordered comparisons would.
template <typename T, bool Maximum>
class FilteredExtremum {
 public:
    explicit FilteredExtremum(const plan::ElementRange& range)
        : lower_(static_cast<T>(range.lower)),
          upper_(static_cast<T>(range.upper)) {
        if (!range.include_lower) {
            lower_ = std::nextafter(lower_, infinity);
        }
        if (!range.include_upper) {
            upper_ = std::nextafter(upper_, -infinity);
        }
    }

    std::optional<T>
    Reduce(const void* data, size_t count) const {
        if (lower_ > upper_) {
            return std::nullopt;
        }
        using Batch = xsimd::batch<T>;
        constexpr size_t width = Batch::size;
        const Batch lower(lower_), upper(upper_);
        const auto* bytes = static_cast<const unsigned char*>(data);
        Batch lanes(empty);
        size_t i = 0;
        for (; count - i >= width; i += width) {
            // Array payloads need not be naturally aligned.
            std::array<T, width> values;
            std::memcpy(values.data(), bytes + i * sizeof(T), sizeof(values));
            const auto x = Batch::load_unaligned(values.data());
            const auto inside = (x >= lower) & (x <= upper);
            const auto candidate = xsimd::select(inside, x, Batch(empty));
            lanes = Maximum ? xsimd::max(lanes, candidate)
                            : xsimd::min(lanes, candidate);
        }
        T best = Maximum ? xsimd::reduce_max(lanes) : xsimd::reduce_min(lanes);
        for (; i < count; ++i) {
            T x;
            std::memcpy(&x, bytes + i * sizeof(T), sizeof(T));
            if (x >= lower_ && x <= upper_) {
                best = Maximum ? std::max(best, x) : std::min(best, x);
            }
        }
        return best == empty ? std::nullopt : std::optional<T>(best);
    }

 private:
    static constexpr T infinity = std::numeric_limits<T>::infinity();
    static constexpr T empty = Maximum ? -infinity : infinity;
    T lower_;
    T upper_;
};

}  // namespace milvus::exec
