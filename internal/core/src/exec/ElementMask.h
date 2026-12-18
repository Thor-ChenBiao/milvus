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
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <xsimd/xsimd.hpp>

namespace milvus::exec::element {

// Masks never outlive this small block of sibling elements.
constexpr int kBlock = 64;

// Approximate the cost of gathering selected elements versus visiting every
// parent. This is only a choice of physical access path, never a row limit.
inline bool
PreferGather(int64_t selected_rows,
             int64_t rows,
             int64_t array_count,
             int64_t element_count) {
    return static_cast<double>(selected_rows) * element_count <
           static_cast<double>(rows) * array_count;
}

inline uint64_t
LowBits(int count) {
    return count == kBlock ? ~uint64_t{0} : (uint64_t{1} << count) - 1;
}

template <typename T>
inline xsimd::batch<T>
Load(const char* data) {
    using Batch = xsimd::batch<T>;
    std::array<T, Batch::size> v;
    std::memcpy(v.data(), data, sizeof(T) * Batch::size);
    return Batch::load_unaligned(v.data());
}

template <typename T>
inline T
LoadOne(const char* data) {
    T value;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

template <typename T>
struct Bounds {
    static constexpr T infinity = std::numeric_limits<T>::infinity();
    T lower = -infinity;
    T upper = infinity;

    void
    Lower(T x, bool inclusive) {
        lower = std::max(lower, inclusive ? x : std::nextafter(x, infinity));
    }
    void
    Upper(T x, bool inclusive) {
        upper = std::min(upper, inclusive ? x : std::nextafter(x, -infinity));
    }

    uint64_t
    Select(const char* data, int count) const {
        using Batch = xsimd::batch<T>;
        constexpr int width = Batch::size;
        static_assert(kBlock % width == 0);
        const Batch lo(lower), hi(upper);
        uint64_t bits = 0;
        int i = 0;
        for (; i + width <= count; i += width) {
            const auto x = Load<T>(data + i * sizeof(T));
            bits |= ((x >= lo) & (x <= hi)).mask() << i;
        }
        for (; i < count; ++i) {
            T x = LoadOne<T>(data + i * sizeof(T));
            bits |= uint64_t(x >= lower && x <= upper) << i;
        }
        return bits;
    }
};

template <typename F>
inline void
ForSelected(uint64_t bits, F&& fn) {
    while (bits) {
        fn(std::countr_zero(bits));
        bits &= bits - 1;
    }
}

// Empty and all-NaN groups have distinct meanings. Keep the same initial
// state as grouped MIN/MAX; testing a sentinel alone is not sufficient.
template <typename T>
struct Extrema {
    T low = std::numeric_limits<T>::max();
    T high = std::numeric_limits<T>::lowest();
    bool found = false;

    void
    Add(const char* data, int count, uint64_t bits) {
        if (!bits) {
            return;
        }
        found = true;
        using Batch = xsimd::batch<T>;
        constexpr int width = Batch::size;
        if (bits == LowBits(count) && count >= width) {
            Batch lo(low), hi(high);
            int i = 0;
            for (; i + width <= count; i += width) {
                const auto x = Load<T>(data + i * sizeof(T));
                lo = xsimd::select(x < lo, x, lo);
                hi = xsimd::select(x > hi, x, hi);
            }
            low = xsimd::reduce_min(lo);
            high = xsimd::reduce_max(hi);
            bits &= ~LowBits(i);
        }
        ForSelected(bits, [&](int i) {
            T x = LoadOne<T>(data + i * sizeof(T));
            low = std::min(low, x);
            high = std::max(high, x);
        });
    }
};
}  // namespace milvus::exec::element
