#include <deep_gemm/layout/mega_moe.hpp>
#include <cassert>
#include <cstdio>

namespace layout = deep_gemm::mega_moe::layout;
using Mode = layout::PodUnionSync;
using WS = layout::Workspace;
constexpr uint64_t MiB = 1024 * 1024;

static void check(const WS& ws) {
    const auto& c = ws.config;
    assert(ws.num_aligned_bytes % (2 * MiB) == 0);
    assert(ws.combine_input.offset + ws.combine_elems * 2 <= ws.shared_output.offset);
    assert(ws.combine_elems == (ws.normal_only ? 1 : 2) * ws.combine_bank_elems);
    assert(ws.regular_records == (c.pod_union_sync == Mode::kOff ? c.num_src_indices : 0));
    assert(ws.src_token_metadata.offset + ws.regular_records * 8 <= ws.expert_token_topk_idx.offset);
    if (ws.normal_only) {
        assert(ws.fast_bank_elems == 0 && ws.urma_jetty_cache.offset == ws.progress.blocks.offset);
        return;
    }
    assert(ws.urma_jetty_cache.offset + 32 * layout::kJettyCacheBytesPerCore <= ws.progress.blocks.offset);
    assert(c.fast_slots % 16 == 0 && c.fast_slots <= 4096);
    assert(c.fast_slots >= (c.num_max_tokens_per_rank < 4096 ? c.num_max_tokens_per_rank : 4096));
    assert(c.required_fast_bank <= ws.fast_bank_elems);
    const auto last = c.get_src_metadata_idx(c.num_experts / c.num_ranks - 1, c.num_ranks - 1,
                                              c.fast_slots - 1, c.fast_slots);
    assert(last + 1 == c.required_fast_bank);
    assert(ws.fast_src_metadata.offset + 16 * ws.fast_bank_elems <= ws.routed_m_block_count.offset);
}

int main() {
    constexpr WS base{{64, 576, 1, 1024, 8, 7168, 3072}};
    constexpr WS view{{64, 576, 1, 96, 8, 7168, 3072}, base.num_max_progress_blocks, base.fast_bank_elems, base.combine_geometry};
    static_assert(view.combine_input.offset == base.combine_input.offset);
    static_assert(view.combine_bank_elems == base.combine_bank_elems);
    static_assert(view.progress.blocks.offset == base.progress.blocks.offset);
    static_assert(view.fast_bank_elems == base.fast_bank_elems);
    static_assert(view.num_aligned_bytes <= base.num_aligned_bytes);
    check(view);
    for (unsigned ep : {8u, 32u, 64u}) {
        assert(layout::supports_combine_urma(ep));
        assert(layout::supports_pod_union(ep) == (ep != 8));
        for (unsigned rows : {1u, 15u, 17u, 48u, 96u, 384u, 576u, 1024u, 2048u, 4095u, 4096u, 8192u}) {
            const WS common{{ep, 576, 1, rows, 8, 7168, 3072}};
            const WS normal{common.config, 0, 0};
            check(common);
            check(normal);
            assert(normal.num_aligned_bytes <= common.num_aligned_bytes);
            if (rows >= 48) assert(normal.num_aligned_bytes < common.num_aligned_bytes);
            uint64_t v5 = 0;
            if (ep != 8) {
                for (auto mode : {Mode::kV2, Mode::kV3, Mode::kV4, Mode::kV5}) {
                    const WS pod{{ep, 576, 1, rows, 8, 7168, 3072, mode}};
                    check(pod);
                    v5 = pod.num_aligned_bytes;
                }
            }
            std::printf("EP%u capacity=%u default=%llu normal=%llu v5=%llu MiB\n", ep, rows,
                        static_cast<unsigned long long>(common.num_aligned_bytes / MiB),
                        static_cast<unsigned long long>(normal.num_aligned_bytes / MiB),
                        static_cast<unsigned long long>(v5 / MiB));
        }
    }
}
