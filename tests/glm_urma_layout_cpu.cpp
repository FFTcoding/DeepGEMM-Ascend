#include <deep_gemm/layout/mega_moe.hpp>
#include <cassert>
#include <cstdio>

namespace layout = deep_gemm::mega_moe::layout;

int main() {
    for (unsigned ep : {8u, 32u, 64u}) {
        assert(layout::supports_combine_urma(ep));
        assert(layout::supports_pod_union(ep) == (ep != 8));
        for (unsigned rows : {96u, 384u}) {
            for (auto mode : {layout::PodUnionSync::kOff, layout::PodUnionSync::kV5}) {
                if (ep == 8 && mode == layout::PodUnionSync::kV5) continue;
                const layout::Workspace ws{{ep, 576, 1, rows, 8, 7168, 3072, mode}};
                assert(ws.config.num_experts % ep == 0);
                assert(ws.num_aligned_bytes >= ws.urma_jetty_cache.offset + 32 * layout::kJettyCacheBytesPerCore);
                assert(ws.num_aligned_bytes % layout::kNumBufferAlignmentBytes == 0);
                std::printf("EP%u capacity=%u sync=%u bytes=%llu\n", ep, rows, unsigned(mode),
                            static_cast<unsigned long long>(ws.num_aligned_bytes));
            }
        }
    }
}
