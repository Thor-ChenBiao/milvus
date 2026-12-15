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

namespace milvus::exec {

struct ElementRange {
    double lower;
    double upper;
    bool include_lower;
    bool include_upper;
};

// A bounded interval guarantees that neither infinity can be an answer.
// Reject unordered values exactly as the two ordered comparisons would.
template <typename T, bool Maximum>
class FilteredExtremum {
 public:
    explicit FilteredExtremum(const ElementRange& range)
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
        // Independent accumulators let the compiler vectorize comparisons
        // without reassociating floating-point arithmetic.
        constexpr size_t width = 32 / sizeof(T);
        std::array<T, width> lanes;
        lanes.fill(empty);
        const auto* bytes = static_cast<const unsigned char*>(data);
        size_t i = 0;
        for (; count - i >= width; i += width) {
            std::array<T, width> values;
            std::memcpy(values.data(), bytes + i * sizeof(T), sizeof(values));
            for (size_t j = 0; j < width; ++j) {
                lanes[j] = Update(lanes[j], values[j]);
            }
        }
        T best = empty;
        for (auto lane : lanes) {
            best = Maximum ? std::max(best, lane) : std::min(best, lane);
        }
        for (; i < count; ++i) {
            T x;
            std::memcpy(&x, bytes + i * sizeof(T), sizeof(T));
            best = Update(best, x);
        }
        return best == empty ? std::nullopt : std::optional<T>(best);
    }

 private:
    T
    Update(T best, T x) const {
        const T candidate = x >= lower_ ? x : empty;
        const T bounded = x <= upper_ ? candidate : empty;
        return Maximum ? std::max(best, bounded) : std::min(best, bounded);
    }
    static constexpr T infinity = std::numeric_limits<T>::infinity();
    static constexpr T empty = Maximum ? -infinity : infinity;
    T lower_;
    T upper_;
};

}  // namespace milvus::exec
