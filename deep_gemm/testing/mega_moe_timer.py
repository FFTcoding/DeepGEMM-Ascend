"""Export scalar issue and readiness intervals in raw device cycles for one forward."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_timer_csv(raw, path, rank, events, version):
    """Decode [lane, header + records, fields]. Only the recorded prefix is valid."""
    capacity = raw.shape[1] - 1
    headers = raw[:, 0]
    for lane, header in enumerate(headers):
        count, start, end, observed_version = map(int, header[:4])
        if observed_version != version or not (0 < start <= end) or count < 0:
            raise ValueError(f'rank {rank}, lane {lane}: invalid timer header {header[:4]}')
        if count > capacity:
            raise ValueError(f'rank {rank}, lane {lane}: {count} events exceed {capacity}; increase --timer-capacity')

    path.parent.mkdir(parents=True, exist_ok=True)
    # Do not leave a partial CSV at the destination if a lane record is invalid.
    with NamedTemporaryFile(mode='w', newline='', dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            writer = csv.writer(tmp)
            writer.writerow(('rank', 'core_group', 'engine', 'event', 'start_cycle', 'end_cycle', 'duration_cycles',
                             'm_block', 'n_block', 'row_begin', 'rows', 'dispatch_or_combine_step', 'k_begin', 'channel_begin'))
            for lane, header in enumerate(headers):
                count, start, end = map(int, header[:3])
                owner = (rank, lane // 3, ('AIC', 'AIV0', 'AIV1')[lane % 3])
                writer.writerow((*owner, 'KERNEL', start, end, end - start, '', '', '', '', '', '', ''))
                for record in raw[lane, 1:count + 1]:
                    event, begin, finish, m, n, row, rows, detail = map(int, record)
                    if not (0 <= event < len(events) and start <= begin <= finish <= end):
                        raise ValueError(f'rank {rank}, lane {lane}: invalid timer record {record}')
                    name = events[event]
                    step = detail if name in ('AIV_DISPATCH_ROW', 'AIV_COMBINE_ROW') else ''
                    k = detail if name in ('AIV_FP4_LOAD_ISSUE', 'AIV_FP4_TO_FP8_ISSUE', 'AIV_FP8_UB_TO_L1_ISSUE') else ''
                    channel = detail if name in ('AIV_EARLY_REDUCE_ISSUE', 'AIV_FINAL_REDUCE_ISSUE') else ''
                    writer.writerow((*owner, name, begin, finish, finish - begin,
                                     *(v if v >= 0 else '' for v in (m, n, row, rows)), step, k, channel))
            tmp.flush()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def capture_timer(case, low_latency, capacity, directory, rank, check_output=False):
    import torch
    from deep_gemm import _C

    lanes, fields, version = _C._mega_moe_timer_layout
    timer = torch.zeros((lanes, capacity + 1, fields), dtype=torch.int64, device=case.y.device)
    if check_output:
        reference = torch.empty_like(case.y)
        case.run_fused(low_latency=low_latency, out=reference)
    case.run_fused(low_latency=low_latency, timer=timer)
    raw = timer.cpu().numpy()
    error = None
    try:
        if check_output and not torch.equal(reference.view(torch.int16), case.y.view(torch.int16)):
            raise ValueError(f'rank {rank}: traced MegaMoE output differs from the untimed forward')
        write_timer_csv(raw, directory / f'rank_{rank}_npu_time.csv', rank, _C._mega_moe_timer_events, version)
    except (ValueError, OSError) as exc:
        error = exc
    # All ranks must take the same exit before the next benchmark collective.
    failures = torch.tensor([int(error is not None)], dtype=torch.int32, device=case.y.device)
    torch.distributed.all_reduce(failures, group=case.buffer.group)
    if failures.item():
        if error is not None:
            raise error
        raise RuntimeError('Timer export failed on another rank; see its error log')
