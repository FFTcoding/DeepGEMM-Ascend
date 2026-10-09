#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/mega_moe/timer.hpp>

namespace deep_gemm::mega_moe::timing {

// Disabled JIT specializations erase every timestamp, store and barrier.
// Each lane owns an append-only log; nested/interleaved stages use independent slots.
template <bool kEnabled>
class Timer {
    __gm__ int64_t* lane_ = nullptr;
    uint32_t capacity_ = 0;
    uint64_t count_ = 0;

public:
    struct Task {
        int64_t id = -1;
        int64_t expert = -1;  // Local routed expert; shared families use expert 0
        int64_t row = -1;
        int64_t n = -1;
        int64_t rows = 0;
    };

    __aicore__ inline Timer(__gm__ int64_t* buffer, uint32_t capacity, uint32_t lane) {
        if constexpr (kEnabled) {
            capacity_ = capacity;
            lane_ = buffer + static_cast<uint64_t>(lane) * (kHeaderWords + static_cast<uint64_t>(capacity) * kRecordWords);
        }
    }

    __aicore__ inline int64_t begin(Event type, const Task& task) {
        if constexpr (kEnabled) {
            const auto slot = count_++;
            // Keep the actual count on overflow. The host rejects incomplete traces.
            if (slot >= capacity_)
                return -1;
            const auto cycle = asc_get_system_cycle();
            const auto record = lane_ + kHeaderWords + slot * kRecordWords;
            asc_store_dev(record + 0, static_cast<int64_t>(type));
            asc_store_dev(record + 1, static_cast<int64_t>(cycle));
            asc_store_dev(record + 2, int64_t{0});
            asc_store_dev(record + 3, task.id);
            asc_store_dev(record + 4, task.expert);
            asc_store_dev(record + 5, task.row);
            asc_store_dev(record + 6, task.n);
            asc_store_dev(record + 7, task.rows);
            return static_cast<int64_t>(slot);
        }
        return -1;
    }

    __aicore__ inline void end(int64_t slot, bool drain) {
        if constexpr (kEnabled) {
            // Capture physical completion for execution segments, without new
            // cross-core synchronization. Wait segments reuse the existing waits.
            if (drain)
                asc_sync_pipe(PIPE_ALL);
            if (slot >= 0)
                asc_store_dev(lane_ + kHeaderWords + slot * kRecordWords + 2,
                              static_cast<int64_t>(asc_get_system_cycle()));
        }
    }

    __aicore__ inline void flush() {
        if constexpr (kEnabled) {
            asc_store_dev(lane_, static_cast<int64_t>(count_));
            asc_store_dev(lane_ + 1, static_cast<int64_t>(kVersion));
            asc_sync_data_barrier(DSB_DDR);
        }
    }

    class Scope {
        Timer& timer_;
        Event type_;
        Task task_;
        int64_t slot_;
        bool drain_;
        bool active_ = true;

    public:
        __aicore__ inline Scope(Timer& timer, Event type, Task task = {}, bool drain = true)
            : timer_(timer), type_(type), task_(task), slot_(timer.begin(type, task)), drain_(drain) {}
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        __aicore__ inline ~Scope() { if (active_) timer_.end(slot_, drain_); }
        // Split compute around an existing dependency wait. Both segments retain
        // the real task identity; no waiting time is charged to compute.
        __aicore__ inline void pause(bool drain = false) {
            if (active_) timer_.end(slot_, drain);
            active_ = false;
        }
        __aicore__ inline void finish() {
            if (active_) timer_.end(slot_, drain_);
            active_ = false;
        }
        __aicore__ inline void resume() { slot_ = timer_.begin(type_, task_); active_ = true; }
    };

    class WaitScope {
        Scope& compute_;
        Scope wait_;

        __aicore__ static inline Timer& pause(Timer& timer, Scope& compute, bool drain) {
            compute.pause(drain);
            return timer;
        }

    public:
        // A pipeline event wait is queued on its pipe. Drain before and after
        // that wait so Scalar timestamps describe completion, not issue time.
        // Scalar GM polling already blocks and needs no added pipe barriers.
        __aicore__ inline WaitScope(Timer& timer, Scope& compute, Event type, Task task, bool pipe_wait = false)
            : compute_(compute), wait_(pause(timer, compute, pipe_wait), type, task, pipe_wait) {}
        __aicore__ inline ~WaitScope() {
            // End wait before opening the resumed compute segment.
            wait_.finish();
            compute_.resume();
        }
    };
};

} // namespace deep_gemm::mega_moe::timing
