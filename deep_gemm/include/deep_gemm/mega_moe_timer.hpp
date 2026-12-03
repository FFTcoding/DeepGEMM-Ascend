#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm::mega_moe {

// Each lane owns its header and event rows. Read the buffer after stream completion.
template <bool Enabled>
struct PipelineTimer;

template <>
struct PipelineTimer<true> {
    __gm__ int64_t* lane;
    uint32_t capacity;
    uint64_t count = 0;
    int64_t start;

    __aicore__ PipelineTimer(__gm__ int64_t* buffer, uint32_t lane_id, uint32_t slots)
        : lane(buffer + static_cast<uint64_t>(lane_id) * (slots + uint64_t{1}) * layout::kTimerFields),
          capacity(slots), start(asc_get_system_cycle()) {}

    struct Span {
        __gm__ int64_t* row;
        __aicore__ ~Span() {
            if (row != nullptr)
                asc_store_dev(row + 2, static_cast<int64_t>(asc_get_system_cycle()));
        }
    };

    __aicore__ Span span(layout::TimerEvent event, int64_t m = -1, int64_t n = -1,
                         int64_t row_begin = -1, int64_t rows = -1, int64_t detail = -1) {
        const auto i = ++count;
        if (i > capacity)
            return {nullptr};
        auto row = lane + i * layout::kTimerFields;
        asc_store_dev(row, static_cast<int64_t>(event));
        asc_store_dev(row + 3, m);
        asc_store_dev(row + 4, n);
        asc_store_dev(row + 5, row_begin);
        asc_store_dev(row + 6, rows);
        asc_store_dev(row + 7, detail);
        asc_store_dev(row + 1, static_cast<int64_t>(asc_get_system_cycle()));
        return {row};
    }

    __aicore__ ~PipelineTimer() {
        const auto end = static_cast<int64_t>(asc_get_system_cycle());
        asc_store_dev(lane, static_cast<int64_t>(count));
        asc_store_dev(lane + 1, start);
        asc_store_dev(lane + 2, end);
        asc_store_dev(lane + 3, layout::kTimerVersion);
    }
};

template <>
struct PipelineTimer<false> {
    struct Span {};
    __aicore__ PipelineTimer(__gm__ int64_t*, uint32_t, uint32_t) {}
    __aicore__ Span span(layout::TimerEvent, int64_t = -1, int64_t = -1, int64_t = -1,
                         int64_t = -1, int64_t = -1) { return {}; }
};

} // namespace deep_gemm::mega_moe
