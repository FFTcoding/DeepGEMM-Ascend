"""CPU protocol tests. Run directly without importing the NPU extension."""

import csv
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mega_moe_timer', ROOT / 'deep_gemm/mega/timer.py')
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


def raw_buffer(capacity=4):
    raw = [[0] * (timer.HEADER_WORDS + capacity * timer.RECORD_WORDS) for _ in range(timer.NUM_LANES)]
    for row in raw:
        row[:10] = [1, timer.VERSION, 0, 1000, 9000, -1, -1, -1, -1, 0]
    return raw


def append(raw, lane, name, start=2000, end=5000, task=64, expert=2, row=256, n=3, rows=32):
    index = raw[lane][0]
    begin = timer.HEADER_WORDS + index * timer.RECORD_WORDS
    raw[lane][begin:begin + timer.RECORD_WORDS] = [timer.EVENT_NAMES.index(name), start, end, task, expert, row, n, rows]
    raw[lane][0] += 1


class TimerTest(unittest.TestCase):
    def test_schema_matches_device(self):
        header = (ROOT / 'deep_gemm/include/deep_gemm/mega_moe/timer.hpp').read_text()
        body = re.search(r'enum Event.*?\{(.*?)\};', header, re.S)[1]
        names = [item.split('=')[0].strip() for item in body.split(',') if item.strip() != 'EVENT_COUNT']
        self.assertEqual(names, list(timer.EVENT_NAMES))
        for cpp, py in (('kNumLanes', 'NUM_LANES'), ('kHeaderWords', 'HEADER_WORDS'),
                        ('kRecordWords', 'RECORD_WORDS'), ('kVersion', 'VERSION')):
            self.assertEqual(int(re.search(cpp + r' = (\d+)', header)[1]), getattr(timer, py))

    def test_lane_mapping_metadata_and_wait_filter(self):
        raw = raw_buffer()
        append(raw, 3, 'AIC_GMM1')
        append(raw, 4, 'AIV_GMM1_PROLOGUE')
        append(raw, 5, 'AIV_SWIGLU_WAIT', end=3000)
        append(raw, 5, 'AIV_SHARED_SWIGLU', start=3000, expert=0)
        events = timer.decode_mega_moe_timer(raw, rank=7)
        stages = [event for event in events if event['event'] != 'KERNEL_TIMING']
        self.assertEqual([event['core_type'] for event in stages], ['AIC', 'AIV0', 'AIV1', 'AIV1'])
        self.assertTrue(all(event['group_id'] == 1 and event['task_wave'] == 2 for event in stages))
        self.assertEqual(stages[0]['duration_us'], 3)
        self.assertEqual(stages[0]['expert_id'], 2)
        self.assertEqual(stages[0]['row_start'], 256)
        self.assertEqual(stages[-1]['expert_kind'], 'shared')
        trace = timer.timer_trace(events, include_wait=False)
        execution = [event for event in trace['traceEvents'] if event['ph'] == 'X']
        self.assertEqual(len(execution), 3)
        self.assertEqual(execution[0]['ts'], 1)
        self.assertEqual(execution[0]['dur'], 3)
        self.assertEqual(execution[0]['pid'], 7)
        json.dumps(trace)

    def test_strided_rows_and_reduce_are_not_scheduler_waves(self):
        raw = raw_buffer()
        append(raw, 2, 'AIV_DISPATCH', row=33, n=-1, rows=1)
        append(raw, 2, 'AIV_COMBINE', row=65, n=-1, rows=1)
        append(raw, 1, 'AIV_COMBINE_REDUCE', expert=-1, row=8, rows=1)
        stages = [event for event in timer.decode_mega_moe_timer(raw) if event['task_id'] >= 0]
        self.assertTrue(all(event['task_wave'] == -1 for event in stages))
        self.assertTrue(all(event['row_count'] == 1 for event in stages))

    def test_reuse_ignores_stale_tail(self):
        raw = raw_buffer()
        append(raw, 0, 'AIC_GMM1')
        self.assertEqual(len(timer.decode_mega_moe_timer(raw)), timer.NUM_LANES + 1)
        raw[0][0] = 1
        raw[0][10:] = [-999] * (len(raw[0]) - 10)
        self.assertEqual(len(timer.decode_mega_moe_timer(raw)), timer.NUM_LANES)

    def test_overflow_and_incomplete_records_rejected(self):
        cases = [(0, 5, 'overflow'), (0, 0, 'count'), (1, 0, 'version'),
                 (2, 999, 'event type'), (3, 0, 'timestamp'), (4, 0, 'timestamp')]
        for offset, value, message in cases:
            with self.subTest(offset=offset, value=value):
                raw = raw_buffer()
                raw[0][offset] = value
                with self.assertRaisesRegex(ValueError, message):
                    timer.decode_mega_moe_timer(raw)
        raw = raw_buffer()
        append(raw, 0, 'AIC_GMM1', end=10000)
        with self.assertRaisesRegex(ValueError, 'outside kernel'):
            timer.decode_mega_moe_timer(raw)
        raw = raw_buffer()
        append(raw, 0, 'AIC_GMM1', rows=-1)
        with self.assertRaisesRegex(ValueError, 'metadata'):
            timer.decode_mega_moe_timer(raw)

    def test_shape_and_cycle_conversion(self):
        for raw in ([], raw_buffer()[:-1], [[0] * 3] * 96):
            with self.assertRaises(ValueError):
                timer.decode_mega_moe_timer(raw)
        for conversion in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                timer.decode_mega_moe_timer(raw_buffer(), cycles_per_us=conversion)
        raw = raw_buffer()
        raw[-1].pop()
        with self.assertRaisesRegex(ValueError, 'row size'):
            timer.decode_mega_moe_timer(raw)
        self.assertEqual(timer.decode_mega_moe_timer(raw_buffer(), cycles_per_us=2000)[0]['duration_us'], 4)

    def test_rank_origins_remain_independent(self):
        raw = raw_buffer()
        append(raw, 0, 'AIC_GMM1')
        events = timer.decode_mega_moe_timer(raw, rank=0)
        for row in raw:
            for index in range(row[0]):
                row[timer.HEADER_WORDS + index * timer.RECORD_WORDS + 1] += 100000
                row[timer.HEADER_WORDS + index * timer.RECORD_WORDS + 2] += 100000
        events += timer.decode_mega_moe_timer(raw, rank=1)
        trace = timer.timer_trace(events)
        self.assertEqual([event['ts'] for event in trace['traceEvents'] if event['ph'] == 'X'], [1, 1])

    def test_export_csv_and_trace(self):
        class Tensor(list):
            dtype = 'int64'
            ndim = 2
            device = SimpleNamespace(type='npu')
            def is_contiguous(self): return True
            def detach(self): return self
            def cpu(self): return self

        raw = Tensor(raw_buffer())
        append(raw, 2, 'AIV_COMBINE', row=33, n=-1, rows=1)
        sync_calls = []
        torch = SimpleNamespace(int64='int64', npu=SimpleNamespace(synchronize=sync_calls.append))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=torch):
            csv_path, trace_path = timer.export_mega_moe_timer(raw, Path(tmp) / 'nested/rank_3', rank=3)
            self.assertEqual(sync_calls, [raw.device])
            with csv_path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), timer.NUM_LANES + 1)
            self.assertEqual(rows[-1]['rank'], '3')
            self.assertTrue(any(row['event'] == 'AIV_COMBINE' and row['row_start'] == '33' for row in rows))
            trace = json.loads(trace_path.read_text())
            stages = [event for event in trace['traceEvents'] if event['ph'] == 'X']
            self.assertEqual(len(stages), 1)
            self.assertEqual(stages[0]['name'], 'AIV_COMBINE')

    @unittest.skipUnless(shutil.which('clang++') or shutil.which('g++'), 'C++ compiler unavailable')
    def test_device_log_enabled_disabled_split_and_overflow(self):
        # Exercise the actual device log helper using CPU substitutes for C-API
        # clock/store/barrier primitives. This verifies the ABI, not NPU execution.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'deep_gemm').mkdir()
            (tmp / 'deep_gemm/ascend.hpp').write_text(r"""
#pragma once
#include <stdint.h>
#define __aicore__
#define __gm__
constexpr int PIPE_ALL = 0, DSB_DDR = 1;
inline int64_t cycles = 100;
inline int barriers = 0;
inline int64_t asc_get_system_cycle() { return ++cycles; }
inline void asc_sync_pipe(int) { ++barriers; ++cycles; }
inline void asc_sync_data_barrier(int) {}
template <typename T> inline void asc_store_dev(T* ptr, T value) { *ptr = value; }
""")
            source = tmp / 'test.cpp'
            source.write_text(r"""
#include <cassert>
#include <vector>
#include <deep_gemm/mega_moe/timer_device.hpp>
using namespace deep_gemm::mega_moe::timing;
int main() {
    constexpr int capacity = 8, stride = kHeaderWords + capacity * kRecordWords;
    std::vector<int64_t> data(kNumLanes * stride, -777);
    Timer<true> timer(data.data(), capacity, 5);
    auto kernel = timer.begin(KERNEL_TIMING, {});
    {
        Timer<true>::Scope compute(timer, AIC_GMM1, {64, 2, 256, 3, 32});
        { Timer<true>::WaitScope wait(timer, compute, AIC_GMM1_WAIT, {64, 2, 256, 3, 32}, true); }
    }
    timer.end(kernel, true);
    timer.flush();
    auto lane = data.data() + 5 * stride;
    assert(lane[0] == 4 && lane[1] == kVersion);
    assert(data[0] == -777 && data[6 * stride] == -777);
    auto event = [&](int i) { return lane + kHeaderWords + i * kRecordWords; };
    assert(event(1)[0] == AIC_GMM1 && event(2)[0] == AIC_GMM1_WAIT && event(3)[0] == AIC_GMM1);
    assert(event(1)[2] < event(2)[1] && event(2)[2] < event(3)[1]);
    for (int i = 1; i <= 3; ++i) {
        assert(event(i)[2] > event(i)[1]);
        assert(event(i)[3] == 64 && event(i)[4] == 2 && event(i)[5] == 256);
        assert(event(i)[6] == 3 && event(i)[7] == 32);
    }
    auto old_data = data;
    auto old_cycles = cycles;
    auto old_barriers = barriers;
    Timer<false> disabled(nullptr, 0, 0);
    { Timer<false>::Scope compute(disabled, AIC_GMM1);
      { Timer<false>::WaitScope wait(disabled, compute, AIC_GMM1_WAIT, {}); } }
    disabled.flush();
    assert(data == old_data && cycles == old_cycles && barriers == old_barriers);
    // Reuse leaves old records intact, but the new count hides them.
    Timer<true> reused(data.data(), capacity, 5);
    auto reused_slot = reused.begin(KERNEL_TIMING, {});
    reused.end(reused_slot, true);
    reused.flush();
    assert(lane[0] == 1 && event(1)[0] == AIC_GMM1);
    // Overflow must preserve the actual count and not touch the following lane.
    Timer<true> overflow(data.data(), capacity, 5);
    for (int i = 0; i < capacity + 3; ++i) overflow.end(overflow.begin(AIC_GMM1, {}), false);
    overflow.flush();
    assert(lane[0] == capacity + 3 && data[6 * stride] == -777);
}
""")
            compiler = shutil.which('clang++') or shutil.which('g++')
            binary = tmp / 'test'
            subprocess.run([compiler, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-I', str(tmp), '-I', str(ROOT / 'deep_gemm/include'),
                            str(source), '-o', str(binary)], check=True, capture_output=True, text=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
