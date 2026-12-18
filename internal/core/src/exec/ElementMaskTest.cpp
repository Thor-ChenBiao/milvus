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

#include "exec/ElementMask.h"

#include <random>
#include <gtest/gtest.h>

namespace milvus::exec::element {
namespace {
template <typename T>
void
CheckMasks() {
    std::mt19937_64 random(42);
    const T infinity = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const std::array<T, 12> cases{-infinity,
                                  -3,
                                  -1,
                                  -0.0,
                                  0,
                                  1,
                                  2,
                                  3,
                                  infinity,
                                  nan,
                                  std::nextafter(T(-1), T(0)),
                                  std::nextafter(T(2), T(0))};
    std::array<char, kBlock * sizeof(T) + 1> storage;
    auto* data = storage.data() + 1;
    for (int n = 0; n <= kBlock; ++n) {
        for (int i = 0; i < n; ++i) {
            const auto v = cases[random() % cases.size()];
            std::memcpy(data + i * sizeof(T), &v, sizeof(T));
        }
        for (int shape = 0; shape < 16; ++shape) {
            Bounds<T> range;
            if (shape & 1) {
                range.Lower(-1, shape & 2);
            }
            if (shape & 4) {
                range.Upper(2, shape & 8);
            }
            uint64_t expected = 0;
            for (int i = 0; i < n; ++i) {
                const auto x = LoadOne<T>(data + i * sizeof(T));
                const bool after =
                    !(shape & 1) || (shape & 2 ? x >= -1 : x > -1);
                const bool before =
                    !(shape & 4) || (shape & 8 ? x <= 2 : x < 2);
                if (after && before && !std::isnan(x)) {
                    expected |= uint64_t{1} << i;
                }
            }
            ASSERT_EQ(expected, range.Select(data, n));
        }
        for (auto mask : {uint64_t{0},
                          LowBits(n),
                          static_cast<uint64_t>(random() & LowBits(n))}) {
            Extrema<T> result;
            result.Add(data, n, mask);
            auto lo = std::numeric_limits<T>::max();
            auto hi = std::numeric_limits<T>::lowest();
            for (int i = 0; i < n; ++i) {
                if ((mask >> i) & 1) {
                    T x = LoadOne<T>(data + i * sizeof(T));
                    lo = std::min(lo, x);
                    hi = std::max(hi, x);
                }
            }
            ASSERT_EQ(result.found, mask != 0);
            ASSERT_EQ(result.low, lo);
            ASSERT_EQ(result.high, hi);
        }
    }
}

TEST(ElementMaskTest, SparseParentsCanStillContainManyElements) {
    EXPECT_TRUE(PreferGather(4, 512, 1024, 4096));
    EXPECT_FALSE(PreferGather(4, 512, 1024, 524288));
    EXPECT_FALSE(PreferGather(512, 512, 1024, 4096));
    EXPECT_TRUE(PreferGather(0, 512, 1024, 524288));
}

TEST(ElementMaskTest, UnalignedBoundsAndExtrema) {
    CheckMasks<float>();
    CheckMasks<double>();
}

TEST(ElementMaskTest, IntersectPredicatesOnSameElement) {
    const float a[] = {1, 2, 3, 4}, b[] = {4, 3, 2, 1};
    Bounds<float> range;
    range.Lower(1, false);
    range.Lower(0, true);
    range.Upper(3, true);
    const auto matches = [&](const float* values) {
        return range.Select(reinterpret_cast<const char*>(values), 4);
    };
    EXPECT_EQ(matches(a) & matches(b), 0b0110);
    range.Upper(2, true);
    EXPECT_EQ(matches(a) & matches(b), 0);
    range.Lower(2, false);
    EXPECT_EQ(matches(a), 0);
}
}  // namespace
}  // namespace milvus::exec::element
