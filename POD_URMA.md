# GLM MegaMoE POD/URMA 接入

目标为 chenxu214/DeepGEMM-Ascend 的 ef6ea0833945056dd6fec1ef611f4f9ee44fa8a1。
移植自 AkiYangDev/DeepGEMM-Ascend 的 348c8efcb5e843417f2fea99357705c7e3e576cd。
保留原 deep_gemm 包名、MegaGate 的 num_token_non_padded、MegaMoE 的 soft_clamp 及其原有调用顺序。
没有引入来源分支的 MegaGate round-robin、MHC Gate 或精简 wheel。

## 编译与检查

在目标仓库根目录，使用已加载 CANN 环境且安装了匹配 torch、torch_npu 的 Python。
建议使用干净的工作树，避免残留旧版原生扩展或 JIT 缓存。推荐和上游一样先用 CANN 9.3。

```bash
git submodule update --init --recursive
python3 -m pip install --no-build-isolation --no-deps --no-cache-dir --force-reinstall .
(cd /tmp && python3 - <<'PY'
import deep_gemm as dg, inspect
print(dg.__file__, dg._C.__file__)
assert hasattr(dg.SymmBuffer, 'prepare_combine_urma')
assert hasattr(dg._C.SymmBuffer, 'prepare_combine_urma')
sig = inspect.signature(dg.fp8_fp4_mega_moe)
print(sig)
assert {'soft_clamp', 'combine_urma'} <= set(sig.parameters)
PY
)
```

升级时一起部署 Python、原生扩展和设备头文件，在所有节点重启进程并重新捕图。
原有调用默认使用 MTE。工作区布局、同步和调度已更新，请重新测量占用和时延。
外部代码不要复用旧版的指针、固化偏移或按旧公式计算的工作区大小。

## 接口

1. 普通 MTE、V0 使用普通 SymmBuffer。V5 另建根 buffer，并传 union_sync='v5' 和 union_port_ids。
   每个 Union 口对应连续八个 EP rank，不同组使用不同的端口 ID。
2. 目标为 32 个可用 AIC。各 rank 在捕图前按同一顺序调用根 buffer 的
   prepare_combine_urma(rank_hosts)，保存返回的设备计数 Tensor。
   EP8 单机使用无参数调用，要求有机内 UBC_CTP 链路。跨机使用真实主机映射。
   所有 view 通过 base 继承通道和同步模式。V5 和普通布局不能共用同一根 buffer。
3. 在写入 MXFP8 数据和 Gate 结果前选择好 buffer。原 fp8_fp4_mega_moe 调用增加
   low_latency=True, combine_urma=True。每个 token 的专家 ID 要唯一，行数不能超过 4096 或工作区容量。
   soft_clamp=True 时用正的有限 activation_clamp。shared_routed_post_scale 会改变数值路径，
   只在调用方明确需要时设置。timer、before_launch、num_ai_cores 为可选关键字。
4. 默认 Flash 策略仅覆盖来源分支已配置的 384 专家模型。576 专家请显式选路。
   若使用 SGLang PR 14，仍需在 SGLang 放行 (576, 8, 7168, 3072)，在真实拓扑 JSON 中加
   "ep64_routes": {"96": "v0", "384": "v5"} 或相应 ep32_routes。该配置用于试验。
   行数按 padding 后实际输入计算。单机 EP8 使用下面的独立脚本。

## NPU 功能测试

每个节点执行一次，内部会拉起 8 个进程。以随机权重执行 576 个路由专家、1 个共享专家、
TopK8、H7168、I3072。省略 --soft-clamp 可测试普通裁剪。各组使用相同参数。
脚本会直接指定后端，跳过 Flash 策略。多机只读取拓扑 JSON 的 rank_hosts 和 V5 所需的 union_port_ids。

```bash
# 单机
WORLD_SIZE=1 RANK=0 python3 tests/smoke_pod_urma.py --backend mte --soft-clamp
WORLD_SIZE=1 RANK=0 python3 tests/smoke_pod_urma.py --backend v0 --soft-clamp

# 多机。WORLD_SIZE 是节点数，EP32 用 4，EP64 用 8。NODE_RANK 从 0 开始。
export MASTER_ADDR="${MASTER_ADDR:?set master IP}" MASTER_PORT=29501
export WORLD_SIZE=8 RANK="${NODE_RANK:?set node index}"
python3 tests/smoke_pod_urma.py --backend v5 --topology /path/to/pod-topology.json --rows 96 384 --soft-clamp
```

URMA 测试在发射前将计数填为 -1，发射后检查每个 rank 的计数已写回且总和为正。
通过表示功能测试中产生了 URMA 流量。精度、吞吐、整模图回放和真实路由还需单独验证。
多机同主机的 peer 仍可走 MTE。V5 仅支持 EP32/64。EP8 每卡 72 个专家，需预留权重转换峰值。

## 低延迟 Dispatch 和 Combine

启用 `combine_urma=True` 后，非 POD 的 EP64 视图在容量不超过 1024、每卡至多 16 个路由专家且 UB 空间足够时，
首个本地专家的 Count 携带路由索引。接收端用全局 slot 表定位源卡和行，先发布 Dispatch 进度，
再独立推进该专家的权重读取。SwiGLU 在权重就绪后消费数据。容量不超过 128 时使用单分片进度计数。

URMA Combine 按本次调用的实际行数选择回传方式。128 至 512 行时把同一源卡上连续的回传行合成至多
4 行的 WRITE，其他行数保持逐行发送。POD 路径保留分组边界。打点中的 Combine 行数按实际提交的行数统计。
多个视图共享根工作区的 Combine Bank 起始位置和间距，视图所需的回传空间不能超过根工作区预留量。

低延迟模式下，EP64、576 个路由专家、当前视图容量为 96 时，AIV0 将两个 NZ 权重槽按 256 B 交错写入 UB。
原有实际行数不超过 32 的低延迟路径继续使用交错布局。仅在容量 1024 的视图中传入 96 行不会命中新条件。

单机 EP8 可用 `python3 tests/test_combine_return_ep8.py` 对照普通 MTE 与低延迟 URMA，
覆盖合包边界、无效路由、不同 Rank 的行数差异及交替复用两个 Bank。

## 无 NPU 的回归检查

```bash
set -e
python3 tests/test_urma_api_cpu.py
python3 tests/test_pod_union_flash_policy_cpu.py
for name in combine_qp_layout combine_window_progress pod_union_schedule glm_urma_layout ep64_count_packet; do
    g++ -std=c++20 -Itests/timer_cpu_stubs -Ideep_gemm/include "tests/${name}_cpu.cpp" -o "/tmp/${name}_cpu"
    "/tmp/${name}_cpu"
done
```

## 紧凑 Workspace

升级时重新构建安装，并重启全部 worker。确保 JIT 引用同一版本的头文件。
默认 SymmBuffer 仍可运行普通 MTE、低延迟 MTE 和 V0。低延迟路径要求每个 Token
选出的专家互不重复。每个快速元数据 Bank 分配的记录数为
`num_experts * align_up(min(num_max_tokens_per_rank, 4096), 16)`。
复用 base 时，视图沿用根 Buffer 的 Bank 间距和进度区，视图所需的快速元数据记录数
不能超过根 Buffer 的预留量。POD Union V2–V5 仅允许低延迟执行，因此省去普通分发元数据。

仅在工作区的所有调用都使用普通 MTE 时才传 `normal_only=True`。
此选项禁用低延迟自动选择，省去第二个 Combine Bank、快速元数据和 Jetty Cache。
所有 Rank 应使用相同选项。视图自动继承该设置。此模式拒绝 URMA 和显式低延迟调用。
Prefill 和低延迟 Decode 共用工作区时应保持默认设置。

```python
buf = deep_gemm.SymmBuffer(group, 576, 1024, 8, 7168, 3072,
                            num_shared_experts=1, normal_only=True)
print(buf.num_bytes / 2**20, "MiB")
```

以下为单个根工作区每 Rank 的申请量（MiB），按 E576、共享专家 1、K8、H7168、I3072
计算。仅包含对齐后的 SymmBuffer，不含 HCOMM、模型权重和其它分配。

| EP | Capacity | bb2336f | 默认 | 普通 MTE 专用 | V5 |
|---|---:|---:|---:|---:|---:|
| 8 | 1024 | 662 | 606 | 486 | 不支持 |
| 64 | 576 | 536 | 480 | 410 | 458 |
| 64 | 1024 | 676 | 622 | 500 | 584 |

单机 8 卡可分别验证两条 MTE 路径。每条命令启动独立进程，输出工作区字节数，
并检查结果形状与有限性。数值精度另用 tests/test_mega_moe.py 验证。

```bash
WORLD_SIZE=1 RANK=0 python3 tests/smoke_pod_urma.py --backend normal --capacity 1024 --rows 48 96 576 1024 --soft-clamp
WORLD_SIZE=1 RANK=0 python3 tests/smoke_pod_urma.py --backend mte --capacity 1024 --rows 48 96 576 1024 --soft-clamp
```
