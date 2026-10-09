#pragma once

#include <stdint.h>

namespace deep_gemm::mega_moe::timing {

// One lane per [AIC, AIV0, AIV1] group. Host/device share this wire format.
inline constexpr uint32_t kNumLanes = 96;
inline constexpr uint32_t kHeaderWords = 2;  // Actual event count, protocol version
inline constexpr uint32_t kRecordWords = 8;
inline constexpr uint32_t kVersion = 1;

enum Event : uint32_t {
    KERNEL_TIMING = 0,
    AIV_RESET,
    AIV_INPUT_CROSS_RANK_SYNC,
    AIV_ROUTE_METADATA,
    AIV_METADATA_WAIT,
    AIC_WAIT_INPUT_PREP,
    AIC_GMM1,
    AIC_GMM1_WAIT,
    AIC_GMM2,
    AIC_GMM2_WAIT,
    AIC_SHARED_GMM1,
    AIC_SHARED_GMM2,
    AIC_OUTPUT_WAIT,
    AIC_FINAL_WAIT,
    AIV_GMM1_PROLOGUE,
    AIV_GMM2_PROLOGUE,
    AIV_DISPATCH,
    AIV_SWIGLU,
    AIV_SHARED_SWIGLU,
    AIV_SWIGLU_WAIT,
    AIV_GMM2_STORE_WAIT,
    AIV_COMBINE,
    AIV_COMBINE_REDUCE,
    AIV_FINAL_CROSS_RANK_WAIT,
    EVENT_COUNT
};

} // namespace deep_gemm::mega_moe::timing
