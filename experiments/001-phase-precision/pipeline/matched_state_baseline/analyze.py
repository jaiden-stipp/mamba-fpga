"""Read-only audit of matched-width simulation, sources and all fitter seeds."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE.parents[2]


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def timing(folder):
    fit = (folder / 'pipeline.fit.summary').read_text()
    detail = (folder / 'pipeline.fit.rpt').read_text()
    sta = (folder / 'pipeline.sta.rpt').read_text()
    summary = (folder / 'pipeline.sta.summary').read_text()
    def number(key):
        return int(re.search(r'^' + re.escape(key) + r'\s*:\s*([\d,]+)', fit, re.M)[1].replace(',', ''))
    slacks, kind = [], ''
    for line in summary.splitlines():
        if line.startswith('Type'):
            kind = line.split(':', 1)[1]
        if line.startswith('Slack') and re.search(r'\bSetup\b', kind):
            slacks.append(float(line.split(':', 1)[1]))
    fmax = [float(m[2]) for m in re.finditer(r';\s*(\d+(?:\.\d+)?) MHz\s*;\s*(\d+(?:\.\d+)?) MHz\s*;\s*clk\s*;', sta)]
    assert slacks and fmax
    paths = []
    for line in sta.splitlines():
        cells = [x.strip() for x in line.split(';')][1:-1]
        if len(cells) == 8 and re.fullmatch(r'-?\d+\.\d+', cells[0]) and cells[3:5] == ['clk', 'clk']:
            paths.append({'slack_ns': float(cells[0]), 'from': cells[1], 'to': cells[2], 'data_delay_ns': float(cells[7])})
    assert paths
    m9k = int(re.search(r'; M9Ks\s*;\s*(\d+) /', detail)[1])
    result = {'worst_setup_slack_ns': min(slacks), 'fmax_MHz': min(fmax),
              'logic_elements': number('Total logic elements'), 'registers': number('Total registers'),
              'multiplier_9bit_elements': number('Embedded Multiplier 9-bit elements'),
              'logical_memory_bits': number('Total memory bits'), 'm9k_blocks': m9k,
              'allocated_m9k_bits': m9k * 9216, 'virtual_pins': number('Total virtual pins'),
              'meets_50MHz': min(slacks) >= 0, 'worst_registered_path': min(paths, key=lambda x: x['slack_ns'])}
    return result


def main():
    inputs = read(HERE / 'inputs.json')
    for name, sha in inputs['source_sha256'].items():
        assert digest(REPO / name) == sha, name
    regression = read(HERE / 'evidence/summary.json')
    assert regression['status'] == 'PASS' and regression['seed'] == 0xe001f032
    assert regression['arithmetic_vectors'] == 96112 and regression['arithmetic_comparisons'] == 384448
    assert read(HERE / 'evidence/first_mismatch.json')['status'] == 'NONE'
    formats = {}
    for bits in (16, 32):
        cases = [x for x in regression['cases'] if x['state_bits'] == bits]
        assert len(cases) == 2
        for case in cases:
            rank = case['rank']
            folder = HERE / f'evidence/fp{bits}/rank{rank}'
            assert case['status'] == 'PASS' and case['negative_control_detected']
            assert case['maximum_bit_reference_error'] == 0
            assert case['unstalled_cycles'] == ([1468] if rank == 1 else [1993])
            for name in ('commands', 'values', 'bc', 'cos_fp32', 'sin_fp32'):
                assert digest(folder / (name + '.hex')) == digest(BASE / f'state_widen_stage/evidence/rank{rank}' / (name + '.hex'))
            expected_states = [int(x, 16) for x in (folder / 'states.hex').read_text().splitlines()]
            expected_outputs = [int(x, 16) for x in (folder / 'outputs.hex').read_text().splitlines()]
            rows = list(csv.DictReader((folder / 'rtl_results.csv').open()))
            states = outputs = 0
            for row in rows:
                token, index = int(row['token']), int(row['index'])
                if row['kind'] == 'state':
                    assert token == states // 1024 and index == states % 1024
                    assert (int(row['wide'], 16) << bits) | int(row['packed'], 16) == expected_states[states]
                    states += 1
                else:
                    assert token == outputs // (8 * rank) and index == outputs % (8 * rank)
                    assert int(row['wide'], 16) == expected_outputs[outputs]
                    outputs += 1
            assert states == 65536 and outputs == 512 * rank
            if bits == 16:
                for name in ('states', 'outputs'):
                    assert digest(folder / (name + '.hex')) == digest(BASE / f'state_widen_stage/evidence/rank{rank}' / (name + '.hex'))
            assert '# FAIL' in (folder / 'negative_control.log').read_text()
        fits = []
        for seed in (1, 2, 3):
            folder = HERE / f'synthesis/fp{bits}/seed{seed}'
            execution = read(folder / 'execution.json')
            assert execution['status'] == 'PASS' and execution['exit_code'] == 0
            assert execution['state_bits'] == bits and execution['fitter_seed'] == seed
            fit_report = (folder / 'pipeline.fit.rpt').read_text()
            effective_seed = re.search(r'; Fitter Initial Placement Seed\s*;\s*(\d+)\s*;', fit_report)
            assert effective_seed and int(effective_seed[1]) == seed
            assert execution['source_sha256']['mamba3_recurrent_tile.sv'] == digest(HERE / 'rtl/mamba3_recurrent_tile.sv')
            for name in ('fp32_functions.svh', 'mamba3_cache_ram.sv'):
                assert execution['source_sha256'][name] == digest(BASE / 'rtl' / name)
            for name in ('qsf', 'sdc'):
                assert execution[name + '_sha256'] == digest(folder / ('pipeline.' + name))
            assert (folder / 'pipeline.sdc').read_bytes() == (BASE / 'state_widen_stage/synthesis/pipeline.sdc').read_bytes()
            qsf = (folder / 'pipeline.qsf').read_text()
            normalized = re.sub(r'^set_parameter -name STATE_BITS \d+\n', '', qsf, flags=re.M)
            normalized = re.sub(r'^set_global_assignment -name SEED \d+\n', '', normalized, flags=re.M)
            historical = (BASE / 'state_widen_stage/synthesis/pipeline.qsf').read_text()
            assert normalized.strip() == historical.strip()
            fits.append({'seed': seed, **timing(folder)})
        formats[str(bits)] = {'main_state_bytes': 1024 * bits // 8, 'unstalled_cycles_per_tile_token': 1468,
                            'fits': fits, 'median_fmax_MHz': statistics.median(x['fmax_MHz'] for x in fits),
                            'fmax_range_MHz': [min(x['fmax_MHz'] for x in fits), max(x['fmax_MHz'] for x in fits)],
                            'precision_metrics': {str(x['rank']): x['precision_metrics'] for x in cases}}
    differences = {}
    for rank in (1, 4):
        codes = {bits: [int(x, 16) for x in (HERE / f'evidence/fp{bits}/rank{rank}/outputs.hex').read_text().splitlines()] for bits in (16, 32)}
        for first in (0, 32 * 8 * rank):
            assert codes[16][first:first + 8 * rank] == codes[32][first:first + 8 * rank], 'Fresh-state output should precede any format-dependent feedback'
        def decode(code):
            return struct.unpack('>f', code.to_bytes(4, 'big'))[0]
        assert any(a != b for a, b in zip(codes[16], codes[32])), 'FP32 feedback control was not exercised'
        results = []
        for name, sl in [('synthetic', slice(0, 32 * 8 * rank)), ('actual_checkpoint_trace', slice(32 * 8 * rank, None))]:
            a, b = codes[16][sl], codes[32][sl]
            errors = [decode(x) - decode(y) for x, y in zip(a, b)]
            results.append({'dataset': name, 'output_count': len(a),
                            'different_fp32_output_codes': sum(x != y for x, y in zip(a, b)),
                            'max_absolute_output_difference': max(map(abs, errors)),
                            'relative_output_rms_vs_fp32_state': math.sqrt(sum(x * x for x in errors) / sum(decode(x) ** 2 for x in b))})
        differences[str(rank)] = results
    result = {'status': 'PASS', 'scope': 'Matched state-storage comparison, same latest pipeline. Routed virtual-I/O estimates only.',
              'historical_starting_fmax_MHz': 10.39, 'previous_single_build_fmax_MHz': 21.77,
              'state_formats': formats, 'fitter_seeds': [1, 2, 3], 'fp16_vs_fp32_feedback': differences,
              'source_sha256': inputs['source_sha256'], 'physical_operation': False, 'inference_speedup_measured': False}
    (HERE / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': 'PASS', 'fits': {k: {'median': v['median_fmax_MHz'], 'range': v['fmax_range_MHz']} for k, v in formats.items()}}))


if __name__ == '__main__':
    main()
