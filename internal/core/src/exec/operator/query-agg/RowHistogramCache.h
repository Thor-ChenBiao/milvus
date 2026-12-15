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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <list>
#include <mutex>

#include "RowHistogram.h"

namespace milvus::exec::histogram {

// The manager tracks both transient construction and retained summaries.
// A reader can outlive eviction, so the final reader releases the charge.
struct Memory {
    virtual ~Memory() = default;
    virtual bool Reserve(size_t bytes) = 0;
    virtual void Release(size_t bytes) = 0;
    virtual void Charge(size_t bytes) = 0;
    virtual void Refund(size_t bytes) = 0;
};

class Cache {
 public:
    struct Key {
        std::weak_ptr<const void> column;
        std::weak_ptr<const void> offsets;
        int64_t field;
        size_t rows;

        bool Expired() const {
            return column.expired() || offsets.expired();
        }

        bool Matches(const Key& other) const {
            return field == other.field && rows == other.rows &&
                   !Expired() && column.lock() == other.column.lock() &&
                   offsets.lock() == other.offsets.lock();
        }
    };

    using Summary = std::shared_ptr<const Rows>;
    struct Build {
        Summary rows;
        bool complete;
    };
    enum class Path { Scan, Hit, Built, Joined, Rejected, Skip, Pressure };
    struct Result {
        Summary rows;
        Path path;
    };

    // At most 8 MiB for entries, row ends and keys, plus transient capacity
    // growth and the construction dictionary.
    static constexpr size_t kReservation = Builder::kMaxBytes + (4U << 20);

    Cache(size_t limit, std::shared_ptr<Memory> memory)
        : limit_(limit), budget_(std::make_shared<Budget>(std::move(memory))) {
    }

    template <typename Make, typename Check>
    Result Get(const Key& key, bool eligible, Make&& make, Check&& check) {
        std::shared_ptr<Slot> slot;
        {
            std::unique_lock lock(mutex_);
            auto it = Find(key);
            if (it != slots_.end()) {
                slot = *it;
                slots_.splice(slots_.begin(), slots_, it);
                if (!eligible && slot->building) {
                    return {nullptr, Path::Scan};
                }
                const bool waited = slot->building;
                while (slot->building) {
                    if (slot->ready.wait_for(lock, std::chrono::milliseconds(10)) ==
                        std::cv_status::timeout) {
                        lock.unlock();
                        check();
                        lock.lock();
                    }
                }
                if (!slot->summary) {
                    return {nullptr, slot->rejected ? Path::Skip : Path::Pressure};
                }
                return {slot->summary, waited ? Path::Joined : Path::Hit};
            }
            if (!eligible) {
                return {nullptr, Path::Scan};
            }
            if (!MakeRoom()) {
                return {nullptr, Path::Pressure};
            }
            slot = std::make_shared<Slot>(key);
            slots_.push_front(slot);
            budget_->used += kReservation;
        }

        // Do not hold the directory lock while reserving memory or reading chunks.
        Reservation reservation(budget_);
        try {
            if (!reservation.Acquire()) {
                Publish(slot, nullptr, false);
                return {nullptr, Path::Pressure};
            }
            auto built = make();
            if (built.rows && built.rows->Bytes() > kReservation) {
                Publish(slot, nullptr, false);
                return {nullptr, Path::Pressure};
            }
            auto result = reservation.Finish(std::move(built.rows));
            // Only the builder can consume a rejected prefix.
            Publish(slot, built.complete ? result : nullptr, !built.complete);
            return {std::move(result), built.complete ? Path::Built : Path::Rejected};
        } catch (...) {
            Publish(slot, nullptr, false);
            throw;
        }
    }

 private:
    struct Budget {
        explicit Budget(std::shared_ptr<Memory> m) : manager(std::move(m)) {
        }
        const std::shared_ptr<Memory> manager;
        std::atomic<size_t> used{0};
    };

    struct Allocation {
        std::shared_ptr<Budget> budget;
        Summary summary;
        size_t charged = 0;
        ~Allocation() {
            summary.reset();
            if (charged) {
                budget->manager->Refund(charged);
                budget->used -= charged;
            }
        }
    };

    struct Reservation {
        explicit Reservation(std::shared_ptr<Budget> b) : budget(std::move(b)) {
        }
        Reservation(const Reservation&) = delete;
        Reservation& operator=(const Reservation&) = delete;
        ~Reservation() {
            if (acquired) {
                budget->manager->Release(kReservation);
            }
            budget->used -= remaining;
        }
        bool Acquire() {
            acquired = budget->manager->Reserve(kReservation);
            return acquired;
        }
        Summary Finish(Summary value) {
            if (!value) {
                return nullptr;
            }
            const size_t bytes = value->Bytes();
            auto holder = std::make_shared<Allocation>();
            holder->budget = budget;
            holder->summary = std::move(value);
            budget->manager->Charge(bytes);
            holder->charged = bytes;
            remaining -= bytes;
            return Summary(holder, holder->summary.get());
        }
        std::shared_ptr<Budget> budget;
        bool acquired = false;
        size_t remaining = kReservation;
    };

    struct Slot {
        explicit Slot(const Key& k) : key(k) {
        }
        Key key;
        bool building = true;
        bool rejected = false;
        Summary summary;
        std::condition_variable ready;
    };

    using Slots = std::list<std::shared_ptr<Slot>>;

    Slots::iterator Find(const Key& key) {
        for (auto it = slots_.begin(); it != slots_.end();) {
            if (!(*it)->building && (*it)->key.Expired()) {
                it = slots_.erase(it);
            } else if ((*it)->key.Matches(key)) {
                return it;
            } else {
                ++it;
            }
        }
        return slots_.end();
    }

    bool MakeRoom() {
        if (limit_ < kReservation) {
            return false;
        }
        auto it = slots_.end();
        while (budget_->used > limit_ - kReservation || slots_.size() >= 512) {
            if (it == slots_.begin()) {
                return false;
            }
            --it;
            if ((*it)->building || (*it)->summary.use_count() > 1 ||
                (!(*it)->summary && slots_.size() < 512)) {
                continue;
            }
            it = slots_.erase(it);
        }
        return true;
    }

    void Publish(const std::shared_ptr<Slot>& slot, Summary summary, bool rejected) {
        {
            std::lock_guard lock(mutex_);
            slot->summary = std::move(summary);
            slot->building = false;
            slot->rejected = rejected;
            if (!slot->summary && !rejected) {
                slots_.remove(slot);
            }
        }
        slot->ready.notify_all();
    }

    const size_t limit_;
    std::shared_ptr<Budget> budget_;
    std::mutex mutex_;
    Slots slots_;
};
}  // namespace milvus::exec::histogram
