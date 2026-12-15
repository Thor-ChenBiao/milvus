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

#include "exec/operator/query-agg/FilteredExtremum.h"

#include <gtest/gtest.h>
#include <random>
#include <vector>

namespace milvus::exec {
namespace {

template <typename T, bool Maximum>
void
CheckFilteredExtrema() {
    constexpr auto inf = std::numeric_limits<T>::infinity();
    const T lo = T(-0.5), hi = T(0.75);
    std::vector<T> values{std::numeric_limits<T>::quiet_NaN(),
                          -inf,
                          inf,
                          std::nextafter(lo, -inf),
                          std::nextafter(hi, inf),
                          lo,
                          hi,
                          std::nextafter(lo, hi),
                          std::nextafter(hi, lo),
                          T(0),
                          T(-0.0)};
    std::mt19937 rng(42);
    std::uniform_real_distribution<T> gen(-1, 1);
    for (size_t i = 0; i < 128; ++i) {
        values.push_back(gen(rng));
    }
    for (auto lower : {lo, T(0), hi}) {
        for (bool left : {true, false}) {
            for (bool right : {true, false}) {
                FilteredExtremum<T, Maximum> op({lower, hi, left, right});
                for (size_t offset = 0; offset < 12; ++offset) {
                    std::optional<T> expected;
                    for (size_t n = 0; n <= values.size() - offset; ++n) {
                        if (n) {
                            T x = values[offset + n - 1];
                            if ((left ? x >= lower : x > lower) &&
                                (right ? x <= hi : x < hi) &&
                                (!expected ||
                                 (Maximum ? x > *expected : x < *expected))) {
                                expected = x;
                            }
                        }
                        ASSERT_EQ(expected,
                                  op.Reduce(values.data() + offset, n))
                            << "offset " << offset << " length " << n;
                    }
                }
            }
        }
    }
}

TEST(FilteredExtremum, MatchesOrderedFloatComparisons) {
    CheckFilteredExtrema<float, true>();
    CheckFilteredExtrema<float, false>();
}
TEST(FilteredExtremum, MatchesOrderedDoubleComparisons) {
    CheckFilteredExtrema<double, true>();
    CheckFilteredExtrema<double, false>();
}

}  // namespace
}  // namespace milvus::exec
