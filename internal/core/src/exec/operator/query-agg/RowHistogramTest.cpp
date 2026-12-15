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
#include <future>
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

TEST(RowHistogram, SamplesMultipleRegions) {
    auto probe = [](bool skew, int labels, int rows) {
        return WorthBuilding(rows, [&](int64_t begin, int64_t end, Builder& b) {
            for (auto i = begin; i < end; ++i) {
                const auto unique = skew && i >= rows * 2 / 3 ? 256 : labels;
                for (int j = 0; j < 256; ++j) {
                    if (!b.Add(std::to_string(j % unique))) {
                        return false;
                    }
                }
                if (!b.EndRow()) {
                    return false;
                }
            }
            return true;
        });
    };
    EXPECT_TRUE(probe(false, 5, 180000));
    EXPECT_FALSE(probe(false, 256, 8192));
    EXPECT_FALSE(probe(true, 5, 8192));
    EXPECT_FALSE(probe(false, 48, 180000));
}

struct TestMemory final : Memory {
    std::atomic<int64_t> loading{0};
    std::atomic<int64_t> loaded{0};
    std::atomic<int> attempts{0};
    bool allow = true;

    bool
    Reserve(size_t bytes) override {
        ++attempts;
        if (allow) {
            loading += bytes;
        }
        return allow;
    }
    void
    Release(size_t bytes) override {
        loading -= bytes;
    }
    void
    Charge(size_t bytes) override {
        loaded += bytes;
    }
    void
    Refund(size_t bytes) override {
        loaded -= bytes;
    }
};

using Path = Cache::Path;

Cache::Build
BuildRows() {
    Builder b(2);
    for (int row = 0; row < 2; ++row) {
        for (int i = 0; i < 16; ++i) {
            b.Add(row ? "x" : "y");
        }
        b.EndRow();
    }
    return {b.Finish(), true};
}

TEST(RowHistogram, RejectionIsSpecificToTheGenerationAndPrefixIsPrivate) {
    auto memory = std::make_shared<TestMemory>();
    Cache cache(Cache::kReservation, memory);
    auto a = std::make_shared<int>(1);
    auto b = std::make_shared<int>(2);
    Cache::Key key{a, b, 1, 2};
    auto check = []() {};
    {
        auto r = cache.Get(
            key,
            true,
            []() { return Cache::Build{BuildRows().rows, false}; },
            check);
        EXPECT_EQ(r.path, Path::Rejected);
        ASSERT_TRUE(r.rows);
        EXPECT_GT(memory->loaded.load(), 0);
        for (int i = 0; i < 30; ++i) {
            auto next = cache.Get(key, true, BuildRows, check);
            EXPECT_EQ(next.path, Path::Skip);
            EXPECT_FALSE(next.rows);
        }
        EXPECT_EQ(memory->attempts.load(), 1);
    }
    EXPECT_EQ(memory->loaded.load(), 0);
    EXPECT_EQ(cache.Get({a, b, 2, 2}, false, BuildRows, check).path,
              Path::Scan);
    EXPECT_EQ(cache.Get({a, b, 2, 2}, true, BuildRows, check).path,
              Path::Built);
    EXPECT_EQ(cache.Get({b, a, 1, 2}, true, BuildRows, check).path,
              Path::Built);
    EXPECT_EQ(cache.Get({a, b, 1, 3}, true, BuildRows, check).path,
              Path::Built);
}

TEST(RowHistogram, PressureAndExceptionsDoNotPoisonCache) {
    auto memory = std::make_shared<TestMemory>();
    auto a = std::make_shared<int>(0);
    Cache::Key key{a, a, 1, 2};
    Cache cache(Cache::kReservation, memory);
    auto check = []() {};
    memory->allow = false;
    EXPECT_EQ(cache.Get(key, true, BuildRows, check).path, Path::Pressure);
    EXPECT_EQ(memory->loading.load(), 0);
    memory->allow = true;
    auto fail = []() -> Cache::Build { throw std::runtime_error("cancelled"); };
    EXPECT_THROW(cache.Get(key, true, fail, check), std::runtime_error);
    EXPECT_EQ(memory->loading.load(), 0);
    EXPECT_EQ(memory->loaded.load(), 0);
    auto built = cache.Get(key, true, BuildRows, check);
    ASSERT_TRUE(built.rows);
    EXPECT_EQ(built.path, Path::Built);
    EXPECT_EQ(memory->attempts.load(), 3);
    EXPECT_EQ(memory->loading.load(), 0);
    EXPECT_EQ(memory->loaded.load(), built.rows->Bytes());
    EXPECT_EQ(cache.Get(key, false, BuildRows, check).path, Path::Hit);
}

TEST(RowHistogram, PinnedReadersHoldBudgetUntilFinalRelease) {
    auto memory = std::make_shared<TestMemory>();
    auto a = std::make_shared<int>(1), b = std::make_shared<int>(2);
    Cache::Summary reader;
    auto check = []() {};
    {
        Cache cache(Cache::kReservation, memory);
        reader = cache.Get({a, a, 1, 2}, true, BuildRows, check).rows;
        ASSERT_TRUE(reader);
        EXPECT_EQ(cache.Get({b, b, 1, 2}, true, BuildRows, check).path,
                  Path::Pressure);
        a.reset();
        EXPECT_EQ(cache.Get({b, b, 1, 2}, true, BuildRows, check).path,
                  Path::Pressure);
        EXPECT_EQ(memory->loaded.load(), reader->Bytes());
        reader.reset();
        EXPECT_EQ(memory->loaded.load(), 0);
        reader = cache.Get({b, b, 1, 2}, true, BuildRows, check).rows;
        ASSERT_TRUE(reader);
    }
    EXPECT_EQ(memory->loaded.load(), reader->Bytes());
    reader.reset();
    EXPECT_EQ(memory->loaded.load(), 0);
}

TEST(RowHistogram, ConcurrentReadersShareOneBuildAndCanCancel) {
    auto memory = std::make_shared<TestMemory>();
    Cache cache(Cache::kReservation, memory);
    auto a = std::make_shared<int>(1);
    Cache::Key key{a, a, 1, 2};
    std::promise<void> entered, release;
    auto proceed = release.get_future().share();
    auto builder = std::async(std::launch::async, [&]() {
        return cache.Get(
            key,
            true,
            [&]() {
                entered.set_value();
                proceed.wait();
                return BuildRows();
            },
            []() {});
    });
    entered.get_future().wait();
    EXPECT_EQ(memory->loading.load(), Cache::kReservation);
    EXPECT_EQ(cache.Get(key, false, BuildRows, []() {}).path, Path::Scan);
    EXPECT_THROW(cache.Get(key,
                           true,
                           BuildRows,
                           []() { throw std::runtime_error("cancelled"); }),
                 std::runtime_error);
    std::vector<std::future<Cache::Result>> readers;
    std::atomic<size_t> waiting{0};
    for (int i = 0; i < 7; ++i) {
        readers.push_back(std::async(std::launch::async, [&]() {
            bool ready = false;
            return cache.Get(key, true, BuildRows, [&]() {
                if (!ready) {
                    ready = true;
                    ++waiting;
                }
            });
        }));
    }
    for (int retry = 0; retry < 1000 && waiting != 7; ++retry) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    release.set_value();
    auto first = builder.get();
    EXPECT_EQ(first.path, Path::Built);
    for (auto& f : readers) {
        auto result = f.get();
        EXPECT_EQ(result.path, Path::Joined);
        EXPECT_EQ(result.rows, first.rows);
    }
    EXPECT_EQ(memory->attempts.load(), 1);
    EXPECT_EQ(memory->loading.load(), 0);
}

}  // namespace
}  // namespace milvus::exec::histogram
