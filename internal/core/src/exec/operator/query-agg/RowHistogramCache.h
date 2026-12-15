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
#include <list>
#include <mutex>

#include "RowHistogram.h"

namespace milvus::exec::histogram {

// A sealed column and its offset mapping are immutable within a generation.
// Weak ownership prevents pinning either object or reusing a segment ID.
class Cache {
 public:
    struct Key {
        std::weak_ptr<const void> column;
        std::weak_ptr<const void> offsets;
        int64_t field;
        size_t rows;

        bool
        Matches(const Key& other) const {
            return field == other.field && rows == other.rows &&
                   !column.expired() && !offsets.expired() &&
                   column.lock() == other.column.lock() &&
                   offsets.lock() == other.offsets.lock();
        }
    };

    explicit Cache(size_t limit) : limit_(limit) {
    }

    std::shared_ptr<const Rows>
    Find(const Key& key) {
        std::lock_guard lock(mutex_);
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            if (it->first.Matches(key)) {
                lru_.splice(lru_.begin(), lru_, it);
                return lru_.front().second;
            }
        }
        return nullptr;
    }

    void
    Insert(const Key& key, const std::shared_ptr<const Rows>& rows) {
        const auto bytes = rows->Bytes();
        if (bytes > limit_) {
            return;
        }
        std::lock_guard lock(mutex_);
        for (auto it = lru_.begin(); it != lru_.end();) {
            if (it->first.column.expired() || it->first.offsets.expired()) {
                used_ -= it->second->Bytes();
                it = lru_.erase(it);
            } else if (it->first.Matches(key)) {
                return;
            } else {
                ++it;
            }
        }
        while (used_ + bytes > limit_ || lru_.size() >= 512) {
            used_ -= lru_.back().second->Bytes();
            lru_.pop_back();
        }
        lru_.emplace_front(key, rows);
        used_ += bytes;
    }

 private:
    const size_t limit_;
    std::mutex mutex_;
    size_t used_ = 0;
    std::list<std::pair<Key, std::shared_ptr<const Rows>>> lru_;
};
}  // namespace milvus::exec::histogram
