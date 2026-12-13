"""Eight local processes per node. Exercise actual MegaMoE launches without a reference model."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

import deep_gemm as dg
from deep_gemm.testing.envs import init_dist
from test_mega_moe import MegaMoECase


def worker(local_rank, args):
    torch.npu.set_device(local_rank)
    rank, ep, group = init_dist(local_rank, 8)
    if dg.get_num_sms() != 32:
        raise RuntimeError('Use a 32-AIC device for POD/URMA')
    if rank == 0:
        print('Loaded', dg.__file__, dg._C.__file__, flush=True)
    root = dg.SymmBuffer(group, 576, args.capacity, 8, 7168, 3072, num_shared_experts=1,
                         union_sync='v5' if args.backend == 'v5' else None,
                         union_port_ids=args.ports, normal_only=args.backend == 'normal')
    case = None
    try:
        counters = None
        if args.backend in ('v0', 'v5'):
            counters = root.prepare_combine_urma(args.hosts)
        case = MegaMoECase(group, 7168, 3072, 576, 8, args.capacity, 1,
                           with_baseline=False, base=root, soft_clamp=args.soft_clamp)
        for rows in args.rows:
            case.create_inputs(rows)
            if counters is not None:
                counters.fill_(-1)
            dist.barrier(group)
            y = case.run_fused(low_latency=args.backend != 'normal', combine_urma=counters is not None)
            torch.npu.synchronize()
            ok = tuple(y.shape) == (rows, 7168) and torch.isfinite(y).all().item()
            total = None
            if counters is not None:
                counts = counters.cpu().long()
                total = counts.sum().item()
                ok = ok and counts.numel() == 32 and counts.min().item() >= 0 and total > 0
            print(f'rank={rank} ep={ep} rows={rows} backend={args.backend} '
                  f'workspace_bytes={root.num_bytes} union={root._union_sync_mode} urma_count={total}', flush=True)
            status = torch.tensor([int(ok)], device='npu', dtype=torch.int32)
            dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
            if not status.item():
                raise RuntimeError(f'Invalid output or no URMA traffic for rows={rows}')
            if rank == 0:
                print(f'PASS {args.backend} rows={rows}', flush=True)
    finally:
        if case is not None:
            case.destroy()
        root.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['normal', 'mte', 'v0', 'v5'], required=True)
    parser.add_argument('--rows', type=int, nargs='+', default=[96, 384])
    parser.add_argument('--capacity', type=int, default=384)
    parser.add_argument('--soft-clamp', action='store_true')
    parser.add_argument('--topology', type=Path)
    args = parser.parse_args()
    nodes = int(os.environ.get('WORLD_SIZE', '1'))
    ep = nodes * 8
    args.hosts = args.ports = None
    if nodes not in (1, 4, 8) or not 0 <= int(os.environ.get('RANK', '0')) < nodes:
        parser.error('WORLD_SIZE must be 1, 4 or 8 nodes and RANK must be the node index')
    if not 1 <= min(args.rows) <= max(args.rows) <= args.capacity <= 4096:
        parser.error('rows must be positive and fit capacity <= 4096')
    if ep == 8 and args.backend == 'v5':
        parser.error('Union V5 requires EP32 or EP64')
    if nodes > 1 and args.backend in ('v0', 'v5'):
        if not args.topology:
            parser.error('Multi-host URMA needs --topology')
        config = json.loads(args.topology.read_text())
        args.hosts = config['rank_hosts']
        # This launcher spawns consecutive ranks on each host. IDs need not start at zero.
        for key in (['rank_hosts', 'union_port_ids'] if args.backend == 'v5' else ['rank_hosts']):
            ids = config[key]
            if (not isinstance(ids, list) or len(ids) != ep
                    or any(type(x) is not int or not 0 <= x < 2**32 for x in ids)
                    or sorted(Counter(ids).values()) != [8] * nodes
                    or any(len(set(ids[i:i+8])) != 1 for i in range(0, ep, 8))):
                parser.error(f'{key} must match consecutive groups of eight ranks')
        if args.backend == 'v5':
            args.ports = config['union_port_ids']
    mp.spawn(worker, args=(args,), nprocs=8)
