"""Per-lane MegaMoE device timestamps and Chrome/Perfetto export.

The wire format is specific to the C-API kernel in this package. It follows
DeepEP's stage/wait separation, but stores a compact append-only log per lane.
The pure decoder needs only Python's standard library.
"""

import csv
import json
import math
from pathlib import Path

NUM_LANES = 96
HEADER_WORDS = 2
RECORD_WORDS = 8
VERSION = 1
DEFAULT_CAPACITY = 16384
EVENT_NAMES = (
    'KERNEL_TIMING',
    'AIV_RESET',
    'AIV_INPUT_CROSS_RANK_SYNC',
    'AIV_ROUTE_METADATA',
    'AIV_METADATA_WAIT',
    'AIC_WAIT_INPUT_PREP',
    'AIC_GMM1',
    'AIC_GMM1_WAIT',
    'AIC_GMM2',
    'AIC_GMM2_WAIT',
    'AIC_SHARED_GMM1',
    'AIC_SHARED_GMM2',
    'AIC_OUTPUT_WAIT',
    'AIC_FINAL_WAIT',
    'AIV_GMM1_PROLOGUE',
    'AIV_GMM2_PROLOGUE',
    'AIV_DISPATCH',
    'AIV_SWIGLU',
    'AIV_SHARED_SWIGLU',
    'AIV_SWIGLU_WAIT',
    'AIV_GMM2_STORE_WAIT',
    'AIV_COMBINE',
    'AIV_COMBINE_REDUCE',
    'AIV_FINAL_CROSS_RANK_WAIT',
)
CSV_FIELDS = ('rank', 'lane', 'group_id', 'core_type', 'event', 'start_cycle',
              'end_cycle', 'duration_us', 'task_id', 'task_wave', 'expert_kind',
              'expert_id', 'row_start', 'n_tile', 'row_count')


def create_mega_moe_timer_buffer(device='npu', capacity=DEFAULT_CAPACITY):
    """Allocate local int64 trace storage (about 96 MiB at default capacity).

    Capacity is the number of records per lane, including waits and split
    execution segments. Every invocation overwrites the count and valid records;
    no memset is needed. Retain the tensor until the kernel's stream completes.
    """
    import torch
    from .. import _C

    if not isinstance(capacity, int) or isinstance(capacity, bool) or not 0 < capacity <= 2**32 - 1:
        raise ValueError('capacity must be a positive uint32')
    schema = (_C._mega_moe_timer_num_lanes, _C._mega_moe_timer_header_words,
              _C._mega_moe_timer_record_words, _C._mega_moe_timer_version)
    if schema != (NUM_LANES, HEADER_WORDS, RECORD_WORDS, VERSION):
        raise RuntimeError('MegaMoE timer schema mismatch; rebuild deep_gemm._C')
    return torch.empty((NUM_LANES, HEADER_WORDS + capacity * RECORD_WORDS),
                       dtype=torch.int64, device=device)


def decode_mega_moe_timer(raw, *, rank=0, cycles_per_us=1000.0):
    """Decode a completed CPU tensor or list of lane rows.

    C-API asc_get_system_cycle uses the system timer (1000 cycles/us on the
    supported target), rather than SIMT/vector clock64. Preserve raw cycles and
    allow an explicit conversion for another platform. Reject overflow instead
    of silently returning an incomplete timeline.
    """
    if not math.isfinite(cycles_per_us) or cycles_per_us <= 0:
        raise ValueError('cycles_per_us must be finite and positive')
    if len(raw) != NUM_LANES:
        raise ValueError(f'timer requires {NUM_LANES} lanes')
    words = len(raw[0])
    if words <= HEADER_WORDS or (words - HEADER_WORDS) % RECORD_WORDS:
        raise ValueError('invalid timer row size')
    capacity = (words - HEADER_WORDS) // RECORD_WORDS
    events = []
    for lane, row in enumerate(raw):
        if len(row) != words:
            raise ValueError(f'timer row size differs: lane={lane}')
        count, version = map(int, row[:HEADER_WORDS])
        if version != VERSION:
            raise ValueError(f'incomplete or unsupported timer: lane={lane}, version={version}')
        if count < 1 or count > capacity:
            raise ValueError(f'timer count/overflow: lane={lane}, count={count}, capacity={capacity}; '
                             'increase timer capacity and rerun')
        # Ignore stale records beyond the count when reusing a buffer.
        records = row[HEADER_WORDS:HEADER_WORDS + count * RECORD_WORDS]
        if hasattr(records, 'tolist'):
            records = records.tolist()
        kernel_bounds = None
        for index in range(count):
            event_id, start, end, task, expert, row_start, n_tile, rows = map(
                int, records[index * RECORD_WORDS:(index + 1) * RECORD_WORDS])
            if not 0 <= event_id < len(EVENT_NAMES):
                raise ValueError(f'invalid event type: lane={lane}, record={index}, type={event_id}')
            if start <= 0 or end < start:
                raise ValueError(f'incomplete timestamp: lane={lane}, record={index}')
            name = EVENT_NAMES[event_id]
            if index == 0:
                if name != 'KERNEL_TIMING':
                    raise ValueError(f'missing kernel timing: lane={lane}')
                kernel_bounds = (start, end)
            elif name == 'KERNEL_TIMING' or not kernel_bounds[0] <= start <= end <= kernel_bounds[1]:
                raise ValueError(f'event outside kernel timing: lane={lane}, record={index}')
            if task < -1 or expert < -1 or row_start < -1 or n_tile < -1 or rows < 0:
                raise ValueError(f'invalid task metadata: lane={lane}, record={index}')
            if end == start:
                continue
            kind = 'shared' if '_SHARED_' in name else 'routed' if expert >= 0 else ''
            events.append(dict(
                rank=rank, lane=lane, group_id=lane // 3,
                core_type=('AIC', 'AIV0', 'AIV1')[lane % 3], event=name,
                start_cycle=start, end_cycle=end, duration_us=(end - start) / cycles_per_us,
                task_id=task, task_wave=task // 32 if task >= 0 and name not in (
                    'AIV_DISPATCH', 'AIV_COMBINE', 'AIV_COMBINE_REDUCE') else -1,
                expert_kind=kind, expert_id=expert, row_start=row_start,
                n_tile=n_tile, row_count=rows))
    return events


def timer_trace(events, *, cycles_per_us=1000.0, include_wait=True):
    """Build a rank-local Chrome trace; rank clocks are not aligned implicitly."""
    if not math.isfinite(cycles_per_us) or cycles_per_us <= 0:
        raise ValueError('cycles_per_us must be finite and positive')
    bases = {}
    for event in events:
        rank = event['rank']
        bases[rank] = min(bases.get(rank, event['start_cycle']), event['start_cycle'])
    trace = []
    for rank in sorted(bases):
        trace.append(dict(name='process_name', ph='M', pid=rank, tid=0,
                          args=dict(name=f'Rank {rank} (local clock)')))
    for rank, lane in sorted({(event['rank'], event['lane']) for event in events}):
        trace.append(dict(name='thread_name', ph='M', pid=rank, tid=lane,
                          args=dict(name=f'Group {lane // 3} / {("AIC", "AIV0", "AIV1")[lane % 3]}')))
    for event in events:
        if event['event'] == 'KERNEL_TIMING' or (not include_wait and 'WAIT' in event['event']):
            continue
        trace.append(dict(
            name=event['event'], cat='wait' if 'WAIT' in event['event'] else 'stage',
            ph='X', pid=event['rank'], tid=event['lane'],
            ts=(event['start_cycle'] - bases[event['rank']]) / cycles_per_us,
            dur=(event['end_cycle'] - event['start_cycle']) / cycles_per_us,
            args={key: event[key] for key in ('task_id', 'task_wave', 'expert_kind',
                                             'expert_id', 'row_start', 'n_tile', 'row_count')}))
    return dict(traceEvents=trace, displayTimeUnit='us')


def export_mega_moe_timer(timer_buffer, output_prefix, *, rank=0, cycles_per_us=1000.0, include_wait=True):
    """Synchronize the producer device and write .csv and .trace.json files.

    Call after one completed fused invocation. Exporting synchronizes the NPU
    and transfers only counted records to Python. Each rank writes its own
    prefix; timestamps use that rank's local origin.
    """
    import torch

    if timer_buffer.dtype != torch.int64 or timer_buffer.ndim != 2 or not timer_buffer.is_contiguous():
        raise ValueError('timer_buffer must be a contiguous 2D int64 tensor')
    if timer_buffer.device.type == 'npu' or timer_buffer.device.type == 'privateuseone':
        torch.npu.synchronize(timer_buffer.device)
    events = decode_mega_moe_timer(timer_buffer.detach().cpu(), rank=rank, cycles_per_us=cycles_per_us)
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(str(prefix) + '.csv')
    trace_path = Path(str(prefix) + '.trace.json')
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(events)
    trace_path.write_text(json.dumps(timer_trace(events, cycles_per_us=cycles_per_us,
                                                 include_wait=include_wait)), encoding='utf-8')
    return csv_path, trace_path
