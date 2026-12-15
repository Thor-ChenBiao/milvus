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

#include <gtest/gtest.h>
#include <map>
#include <random>
#include <thread>
#include "exec/operator/query-agg/RowHistogramCache.h"

namespace milvus::exec::histogram {
namespace {

TEST(RowHistogram, ChangedSelectionsAndOwnedStrings) {
    Builder builder(3);
    const std::string embedded("A\0B", 3);
    for (int row = 0; row < 3; ++row) {
        if (row != 1) {
            for (int i = 0; i < 20; ++i) {
                ASSERT_TRUE(builder.Add(std::string(i % 2 ? "" : embedded)));
                ASSERT_TRUE(builder.Add(std::to_string(row)));
            }
        }
        ASSERT_TRUE(builder.EndRow());
    }
    auto h = builder.Finish();
    ASSERT_TRUE(h);
    ASSERT_EQ(h->keys.size(), 4);
    EXPECT_EQ(h->keys[0], embedded);
    std::vector<int64_t> c(4);
    h->AddRow(1, c);
    EXPECT_EQ(c, (std::vector<int64_t>{0, 0, 0, 0}));
    h->AddRow(2, c);
    EXPECT_EQ(c, (std::vector<int64_t>{10, 0, 10, 20}));
    h->AddRow(0, c);
    EXPECT_EQ(c, (std::vector<int64_t>{20, 20, 20, 20}));
}

TEST(RowHistogram, CompareWithUncompressedCounts) {
    std::mt19937 rng(101);
    std::vector<std::vector<std::string>> input(400);
    Builder b(input.size());
    for (auto& row : input) {
        auto first = rng() % 100;
        int size = rng() % 200;
        for (int j = 0; j < size; ++j) {
            auto label = std::to_string(first + rng() % 5);
            row.push_back(label);
            ASSERT_TRUE(b.Add(label));
        }
        ASSERT_TRUE(b.EndRow());
    }
    auto h = b.Finish();
    ASSERT_TRUE(h);
    for (int filter = 0; filter < 25; ++filter) {
        std::map<std::string, int64_t> reference, actual;
        std::vector<int64_t> counts(h->keys.size());
        for (size_t row = 0; row < input.size(); ++row) {
            if (rng() % 25 < static_cast<unsigned>(filter)) {
                for (const auto& v : input[row]) {
                    ++reference[v];
                }
                h->AddRow(row, counts);
            }
        }
        for (size_t i = 0; i < counts.size(); ++i) {
            if (counts[i]) {
                actual[h->keys[i]] = counts[i];
            }
        }
        EXPECT_EQ(actual, reference);
    }
}

TEST(RowHistogram, DenseRowsAndOverflow) {
    constexpr size_t rows = 180000;
    Builder b(rows);
    for (size_t i = 0; i < rows; ++i) {
        for (int j = 0; j < 4; ++j) {
            for (const auto* s : {"a", "b", "c", "d", "e"}) {
                ASSERT_TRUE(b.Add(s));
            }
        }
        ASSERT_TRUE(b.EndRow());
    }
    auto h = b.Finish();
    ASSERT_TRUE(h);
    ASSERT_LT(h->Bytes(), Builder::kMaxBytes);
    std::vector<int64_t> counts(5);
    h->AddRow(rows - 1, counts);
    EXPECT_EQ(counts, (std::vector<int64_t>{4, 4, 4, 4, 4}));

    Builder big(2);
    for (int i = 0; i < 150000; ++i) {
        ASSERT_TRUE(big.Add("same"));
    }
    ASSERT_TRUE(big.EndRow());
    ASSERT_TRUE(big.Add("same"));
    ASSERT_TRUE(big.EndRow());
    auto overflow = big.Finish();
    ASSERT_TRUE(overflow);
    std::vector<int64_t> total(1);
    overflow->AddRow(0, total);
    EXPECT_EQ(total[0], 150000);
    overflow->AddRow(1, total);
    EXPECT_EQ(total[0], 150001);
}

TEST(RowHistogram, RejectedRowIsNotCountedTwice) {
    Builder b(3);
    ASSERT_TRUE(b.Add("0"));
    ASSERT_TRUE(b.EndRow());
    ASSERT_TRUE(b.EndRow());
    for (size_t i = 0; i < Builder::kMaxKeys; ++i) {
        ASSERT_TRUE(b.Add(std::to_string(i)));
    }
    ASSERT_FALSE(b.Add("over"));
    auto prefix = b.TakeCompletedRows();
    ASSERT_EQ(prefix->ends.size(), 2);
    ASSERT_EQ(prefix->entries.size(), 1);
    std::vector<int64_t> counts(prefix->keys.size());
    prefix->AddRow(0, counts);
    prefix->AddRow(1, counts);
    EXPECT_EQ(counts[0], 1);
}

TEST(RowHistogram, RejectLargeOrUnhelpfulSummaries) {
    Builder empty(2);
    ASSERT_TRUE(empty.EndRow());
    ASSERT_TRUE(empty.EndRow());
    EXPECT_FALSE(empty.Finish());
    Builder sparse(1);
    ASSERT_TRUE(sparse.Add("x"));
    ASSERT_TRUE(sparse.EndRow());
    EXPECT_FALSE(sparse.Finish());
    Builder many(1);
    for (size_t i = 0; i < Builder::kMaxKeys; ++i) {
        ASSERT_TRUE(many.Add(std::to_string(i)));
    }
    EXPECT_FALSE(many.Add("over"));
}

TEST(RowHistogram, EvictionAndGenerationBoundaries) {
    auto h = std::make_shared<Rows>();
    Cache cache(h->Bytes());
    auto a = std::make_shared<int>(1), b = std::make_shared<int>(2);
    Cache::Key key{a, b, 1, 12}, other{a, b, 2, 12};
    cache.Insert(key, h);
    EXPECT_EQ(cache.Find(key), h);
    EXPECT_FALSE(cache.Find({a, b, 1, 11}));
    EXPECT_FALSE(cache.Find({b, a, 1, 12}));
    cache.Insert(other, h);
    EXPECT_FALSE(cache.Find(key));
    EXPECT_EQ(cache.Find(other), h);
    a.reset();
    EXPECT_FALSE(cache.Find(other));
}

TEST(RowHistogram, ReadersHoldSnapshotAcrossEviction) {
    auto h = std::make_shared<Rows>();
    Cache cache(h->Bytes());
    auto owner = std::make_shared<int>(1);
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&, i]() {
            Cache::Key key{owner, owner, i % 2, 20};
            for (int n = 0; n < 500; ++n) {
                cache.Insert(key, h);
                auto value = cache.Find(key);
                EXPECT_TRUE(!value || value == h);
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
}

}  // namespace
}  // namespace milvus::exec::histogram
