"""Matched FP16/FP32 storage comparison with unchanged FP32 arithmetic/schedule.

Retains all previous evidence. Does not program hardware or time GPU inference.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from reference import fp32_case

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE.parents[2]
SEEDS = (1, 2, 3)
HEX_FILES = ('commands', 'values', 'bc', 'states', 'outputs', 'cos_fp32', 'sin_fp32')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf8')


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def identity():
    paths = [BASE / 'regression.py', BASE / 'rtl/fp32_functions.svh', BASE / 'rtl/mamba3_cache_ram.sv',
             BASE / 'rtl/tb_fp32.sv', HERE / 'reference.py', HERE / 'run_experiment.py', *sorted((HERE / 'rtl').glob('*.sv'))]
    hashes = {str(p.relative_to(REPO)).replace('\\', '/'): digest(p) for p in paths}
    key = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
    return key, hashes


def setup():
    key, hashes = identity()
    scratch = REPO / '.artifacts' / f'e001-matched-state-{key}'
    scratch.mkdir(parents=True, exist_ok=True)
    write_json(HERE / 'inputs.json', {'source_sha256': hashes, 'scratch_id': key,
               'parent_commit': 'e6848e7', 'seed': 0xe001f032, 'fitter_seeds': list(SEEDS),
               'state_bits': [16, 32], 'compute': 'FP32 RNE, separate multiply/add',
               'note': 'Same pipeline and issue schedule for both widths. Fixed 32-bit debug output with zero padding for FP16.'})
    return scratch


def prepare_rtl(stage):
    stage.mkdir(parents=True, exist_ok=True)
    for name in ('mamba3_cache_ram.sv', 'fp32_functions.svh', 'tb_fp32.sv'):
        shutil.copy2(BASE / 'rtl' / name, stage / name)
    for p in (HERE / 'rtl').glob('*.sv'):
        shutil.copy2(p, stage / p.name)


def regression(args):
    base = module(BASE / 'regression.py', 'original_e001_reference')
    scratch = setup() / 'simulation'
    prepare_rtl(scratch)
    out = HERE / 'evidence'
    out.mkdir(exist_ok=True)
    write_json(out / 'summary.json', {'status': 'RUNNING', 'seed': base.SEED})
    (out / 'PASS_FAIL.log').write_text(f'RUNNING seed=0x{base.SEED:08x}\n')
    write_json(out / 'first_mismatch.json', {'status': 'NONE', 'first': None, 'historical_oracle_changed': False})
    bins = {n: args.modelsim_bin / (n + '.exe') for n in ('vlib', 'vlog', 'vsim')}
    count = base.arithmetic_vectors(scratch)
    code, version = base.run([bins['vsim'], '-version'], scratch)
    assert code == 0, version
    code, log = base.run([bins['vlib'], 'simlib'], scratch)
    assert code == 0, log
    vendor = args.quartus_bin.parent / 'eda/sim_lib/altera_mf.v'
    code, log = base.run([bins['vlog'], '-sv', '-work', 'simlib', '+incdir+.', vendor,
                          'mamba3_cache_ram.sv', 'mamba3_recurrent_tile.sv', 'tb_fp32.sv', 'tb_recurrent_tile.sv'], scratch)
    (out / 'compile.log').write_text(log)
    assert code == 0 and 'Errors: 0' in log, log[-6000:]
    prefix = [bins['vsim'], '-c', '-onfinish', 'exit', '-lib', 'simlib']
    suffix = ['-do', 'onerror {quit -code 1}; run -all; quit -code 0']
    code, log = base.run(prefix + ['tb_fp32', f'-gCOUNT={count}'] + suffix, scratch)
    (out / 'arithmetic.log').write_text(base.transcript(log))
    base.require_pass(code, log)
    records = []
    for bits in (16, 32):
        for rank in (1, 4):
            info = base.build_case(scratch, rank, BASE / 'traces') if bits == 16 else fp32_case(base, scratch, rank, BASE / 'traces')
            case = out / f'fp{bits}' / f'rank{rank}'
            case.mkdir(parents=True, exist_ok=True)
            for name in HEX_FILES:
                shutil.copy2(scratch / (name + '.hex'), case / (name + '.hex'))
                if bits == 16 or name not in ('states', 'outputs'):
                    assert digest(case / (name + '.hex')) == digest(BASE / f'state_widen_stage/evidence/rank{rank}' / (name + '.hex')), (bits, rank, name)
            command = prefix + ['tb_recurrent_tile', f'-gRANK={rank}', f'-gTOKENS={base.TOKENS}', f'-gSTATE_BITS={bits}']
            code, log = base.run(command + suffix, scratch)
            (case / 'simulation.log').write_text(base.transcript(log))
            if (scratch / 'rtl_results.csv').exists():
                shutil.copy2(scratch / 'rtl_results.csv', case / 'rtl_results.csv')
            mismatch = re.search(r'^# MISMATCH.*$', log, re.M)
            if mismatch:
                write_json(out / 'first_mismatch.json', {'status': 'FAIL', 'first': {'state_bits': bits, 'rank': rank, 'line': mismatch[0]}, 'historical_oracle_changed': False})
            base.require_pass(code, log)
            states = [int(x, 16) for x in (case / 'states.hex').read_text().splitlines()]
            outputs = [int(x, 16) for x in (case / 'outputs.hex').read_text().splitlines()]
            rows = list(csv.DictReader((case / 'rtl_results.csv').open()))
            assert len(rows) == len(states) + len(outputs)
            writes = reads = 0
            for row in rows:
                token, index = int(row['token']), int(row['index'])
                if row['kind'] == 'state':
                    assert token == writes // 1024 and index == writes % 1024
                    assert (int(row['wide'], 16) << bits) | int(row['packed'], 16) == states[writes]
                    if bits == 32:
                        assert row['wide'] == row['packed']
                    else:
                        assert int(row['packed'], 16) >> 16 == 0
                    writes += 1
                else:
                    assert token == reads // (8 * rank) and index == reads % (8 * rank)
                    assert int(row['wide'], 16) == outputs[reads]
                    reads += 1
            if bits == 16:
                original = list(csv.DictReader((BASE / f'state_widen_stage/evidence/rank{rank}/rtl_results.csv').open()))
                assert len(rows) == len(original)
                for new, old in zip(rows, original):
                    assert all(new[k] == old[k] for k in ('kind', 'token', 'index', 'wide', 'cycle'))
                    assert int(new['packed'], 16) == int(old['packed'], 16)
            assert writes == info['state_writes'] == 65536
            assert reads == info['outputs'] == 64 * 8 * rank
            assert f'RESULT rank={rank} tokens=64 writes={writes} outputs={reads} errors=0 ' in log
            if rank == 1:
                assert f'RESULT STORAGE reads=65536 persistent_bits={bits} read_bits=32' in log
            cycles = [int(v) for v in re.findall(r'TOKEN token=\d+ cycles=(\d+)', log)]
            assert len(cycles) == 64
            code, negative = base.run(command + ['+CORRUPT'] + suffix, scratch)
            (case / 'negative_control.log').write_text(base.transcript(negative))
            assert '# FAIL' in negative and 'errors=1 ' in negative and '# PASS' not in negative
            info.update(state_bits=bits, status='PASS', maximum_bit_reference_error=0,
                        negative_control_detected=True, unstalled_cycles=sorted(set(cycles[::2])),
                        source_input_files_identical=True, historical_fp16_goldens_identical=bits == 16,
                        total_main_state_bytes=8 * 128 * bits // 8)
            records.append(info)
            print(f'PASS FP{bits} rank={rank}: writes={writes}, outputs={reads}, unstalled_cycles={info["unstalled_cycles"]}', flush=True)
    for rank in (1, 4):
        selected = [r for r in records if r['rank'] == rank]
        assert selected[0]['unstalled_cycles'] == selected[1]['unstalled_cycles']
    summary = {'status': 'PASS', 'seed': base.SEED, 'arithmetic_vectors': count, 'arithmetic_comparisons': count * 4,
               'simulator': version.strip(), 'vendor_library_sha256': digest(vendor), 'cases': records,
               'scope': 'Matched recurrent tile simulation. FP32 storage uses its own exact NumPy oracle. No full-model or physical FPGA claims.'}
    write_json(out / 'summary.json', summary)
    lines = [f'PASS seed=0x{base.SEED:08x}', f'Primitive vectors={count} comparisons={count * 4}']
    lines += [f"PASS FP{r['state_bits']} rank={r['rank']} writes={r['state_writes']} outputs={r['outputs']} max_bit_error=0 negative_control=detected unstalled_cycles={r['unstalled_cycles']}" for r in records]
    (out / 'PASS_FAIL.log').write_text('\n'.join(lines) + '\n')


def synthesize_case(args, scratch, bits, seed):
    stage = scratch / f'fp{bits}-seed{seed}'
    prepare_rtl(stage)
    for name in ('cos_fp32.hex', 'sin_fp32.hex'):
        shutil.copy2(BASE / 'state_widen_stage/evidence/rank1' / name, stage / name)
    reference = BASE / 'state_widen_stage/synthesis'
    qsf = (reference / 'pipeline.qsf').read_text() + f'\nset_parameter -name STATE_BITS {bits}\nset_global_assignment -name SEED {seed}\n'
    (stage / 'pipeline.qsf').write_text(qsf)
    shutil.copy2(reference / 'pipeline.sdc', stage / 'pipeline.sdc')
    (stage / 'pipeline.qpf').write_text('PROJECT_REVISION = "pipeline"\n')
    out = HERE / 'synthesis' / f'fp{bits}' / f'seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    command = [str(args.quartus_bin / 'quartus_sh.exe'), '--flow', 'compile', 'pipeline']
    started = time.time()
    write_json(out / 'execution.json', {'status': 'RUNNING', 'command': command, 'state_bits': bits, 'fitter_seed': seed})
    print(f'START synthesis FP{bits} seed={seed}', flush=True)
    with (stage / 'build.log').open('w') as log:
        result = subprocess.run(command, cwd=stage, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    for directory in (stage, stage / 'output_files'):
        for p in directory.iterdir() if directory.exists() else []:
            if p.is_file() and (p.suffix in ('.rpt', '.summary') or p.name in ('pipeline.qsf', 'pipeline.sdc', 'build.log')):
                shutil.copy2(p, out / p.name)
    record = {'status': 'PASS' if result.returncode == 0 else 'FAIL', 'exit_code': result.returncode,
              'state_bits': bits, 'rank': 1, 'P': 8, 'N': 128, 'fitter_seed': seed,
              'clock_constraint_MHz': 50, 'virtual_io': True, 'board_programmed': False,
              'command': command, 'elapsed_seconds': round(time.time() - started, 2),
              'source_sha256': {name: digest(stage / name) for name in ('mamba3_recurrent_tile.sv', 'mamba3_cache_ram.sv', 'fp32_functions.svh')},
              'qsf_sha256': digest(stage / 'pipeline.qsf'), 'sdc_sha256': digest(stage / 'pipeline.sdc')}
    write_json(out / 'execution.json', record)
    print(f"{record['status']} synthesis FP{bits} seed={seed} elapsed={record['elapsed_seconds']}s", flush=True)
    assert result.returncode == 0, str(out / 'build.log')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('regression', 'synthesis'))
    parser.add_argument('--modelsim-bin', type=Path, default=Path('C:/intelFPGA/18.1/modelsim_ase/win32aloem'))
    parser.add_argument('--quartus-bin', type=Path, default=Path('C:/intelFPGA_lite/18.1/quartus/bin64'))
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if args.phase == 'regression':
        try:
            regression(args)
        except Exception as error:
            (HERE / 'evidence/PASS_FAIL.log').write_text(f'FAIL {type(error).__name__}: {error}\n')
            raise
    else:
        scratch = setup() / 'quartus'
        jobs = [(bits, seed) for seed in SEEDS for bits in (16, 32)]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(synthesize_case, args, scratch, bits, seed) for bits, seed in jobs]
            records = [f.result() for f in as_completed(futures)]
        write_json(HERE / 'synthesis/summary.json', {'status': 'PASS', 'cases': sorted(records, key=lambda x: (x['state_bits'], x['fitter_seed']))})


if __name__ == '__main__':
    main()
