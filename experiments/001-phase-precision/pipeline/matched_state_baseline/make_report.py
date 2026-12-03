"""Render the audited comparison; does not run or alter any experiment."""
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def main():
    comparison = json.loads((HERE / 'comparison.json').read_text())
    assert comparison['status'] == 'PASS'
    formats = comparison['state_formats']
    def summary(bits, key, digits=0):
        values = [x[key] for x in formats[str(bits)]['fits']]
        def value(x):
            return f'{x:,.{digits}f}' if digits else f'{x:,.0f}'
        if min(values) == max(values):
            return value(values[0])
        return f'{value(statistics.median(values))} ({value(min(values))} to {value(max(values))})'
    metrics = [('Worst-corner Fmax estimate (MHz)', 'fmax_MHz', 2),
               ('Worst setup slack at 50 MHz (ns)', 'worst_setup_slack_ns', 3),
               ('Logic elements', 'logic_elements', 0), ('Registers', 'registers', 0),
               ('Nine-bit multiplier elements', 'multiplier_9bit_elements', 0),
               ('Logical memory bits, all inferred memories', 'logical_memory_bits', 0),
               ('Physical M9K blocks', 'm9k_blocks', 0), ('Allocated M9K bits', 'allocated_m9k_bits', 0),
               ('Fitted virtual pins', 'virtual_pins', 0)]
    lines = ['# E001 matched FP32-state baseline', '',
             'A new **uncompressed FP32-state control** uses the same cumulative E001 pipeline as the FP16 candidate. '
             'This is a stronger storage-format comparison than contrasting the latest pipeline with the original '
             '10.39 MHz development implementation. Historical sources and evidence remain unchanged.', '',
             'The arithmetic functions remain combinational internally. This experiment does not establish a '
             'competitive pipelined-FPU baseline, physical FPGA operation, or complete-model acceleration.', '',
             '## Matched synthesis results', '',
             'Rank 1, N=128, P=8; Quartus Lite 18.1, EP4CE115F29C7, FAST_FIT, 20 ns clock constraint, '
             'virtual non-clock I/O. Each format has explicit fitter seeds **1, 2, 3**. '
             'Entries with a range show the median followed by the minimum and maximum. These are not confidence intervals.', '',
             '| Metric | FP32-state control | FP16-state candidate |',
             '|---|---:|---:|', '| Main-state payload per tile | 4,096 bytes | 2,048 bytes |',
             '| Unstalled cycles per tile/token | 1,468 | 1,468 |']
    for label, key, digits in metrics:
        lines.append(f'| {label} | {summary(32,key,digits)} | {summary(16,key,digits)} |')
    for bits in (32, 16):
        passed = sum(x['meets_50MHz'] for x in formats[str(bits)]['fits'])
        lines.append(f'\nFP{bits}: {passed}/3 routed implementations meet the 50 MHz setup target.')
    lines += ['', '### Every seed', '', '| State | Seed | Fmax MHz | Worst setup ns | LEs | Registers | M9Ks |', '|---|---:|---:|---:|---:|---:|---:|']
    for bits in (32, 16):
        for x in formats[str(bits)]['fits']:
            lines.append(f"| FP{bits} | {x['seed']} | {x['fmax_MHz']:.2f} | {x['worst_setup_slack_ns']:.3f} | {x['logic_elements']:,} | {x['registers']:,} | {x['m9k_blocks']} |")
    a, b = formats['16']['fmax_range_MHz'], formats['32']['fmax_range_MHz']
    lines += ['', '## What this establishes', '',
              '- FP16 halves the **main-state payload**, while additional caches, buffers and physical RAM allocation remain separately counted.',
              '- At a common valid clock, both designs have the same measured cycle schedule. State compression alone does not reduce cycles per token in this resident-memory prototype.',
              '- The controls use identical FP32 arithmetic, register boundaries, issue order and source files. STATE_BITS changes the persistent representation and its read/write conversions.',
              '- Each same-seed pair has identical SDC and QSF apart from STATE_BITS. No clock relaxation, multicycle exception, or best-seed selection is introduced.',
              '- Both new controls expose a 32-bit stored-code verification port, zero padded for FP16. The historical design exposed 16 bits, so its old timing point must not be substituted for the newly compiled FP16 control.']
    if max(a[0], b[0]) <= min(a[1], b[1]):
        lines += ['', 'The Fmax ranges overlap. These runs do not support a robust clock-frequency advantage '
                  'from FP16 storage alone. The directly established benefit is the reduced main-state payload, '
                  'with the measured RAM, logic and numerical costs shown here.']
    else:
        lines += ['', 'The observed Fmax ranges differ in this three-seed sample. Treat that as an implementation '
                  'observation, not a universal frequency or inference-speed advantage.']
    lines += ['', '## Exact verification', '',
              'Seed **0xe001f032**. The unchanged primitive suite passes **96,112 vectors / 384,448 comparisons**, '
              'including every FP16 bit pattern. Each storage width separately passes rank 1 and rank 4: '
              '**131,072 state writes and 2,560 outputs per width**, with zero error against its own exact reference.', '',
              'The FP16 candidate reproduces the historical golden files byte-for-byte and every exported numeric '
              'value and cycle. FP32 feedback uses independently calculated NumPy expected results in '
              '[reference.py](reference.py). Removing FP16 feedback rounding intentionally changes later values; '
              'the original oracle was not loosened. The first output token after each reset agrees across '
              'formats, and later outputs differ, confirming that the feedback distinction is exercised.', '',
              'Each case retains input pauses, output backpressure, reset-in-flight and alignment checks. '
              'A deliberately corrupted expected code fails each width/rank case with one error. '
              '[First mismatch record](evidence/first_mismatch.json): no candidate numerical mismatch.', '',
              'Read the [PASS/FAIL log](evidence/PASS_FAIL.log), [simulation summary](evidence/summary.json), '
              '[source hashes](inputs.json), and [audited comparison](comparison.json).', '',
              '## Separate higher-precision error', '',
              'Actual checkpoint-input half of the existing trace, 32 tokens per rank. Error is relative to FP64 '
              'state feedback and true trigonometry of the accumulated 16-bit phase, using the same supplied '
              'increments and frozen upstream activations. These are block-output errors, not model accuracy.', '',
              '| Rank | State | Maximum absolute output error vs FP64 | Relative RMS output error vs FP64 |',
              '|---|---|---:|---:|']
    for rank in (1, 4):
        for bits in (32, 16):
            metric = next(x for x in formats[str(bits)]['precision_metrics'][str(rank)] if x['dataset'] == 'actual_checkpoint_trace')
            lines.append(f"| {rank} | FP{bits} | {metric['output_max_abs_error_vs_float64']:.9g} | {100*metric['output_relative_rms_vs_float64']:.6f}% |")
    lines += ['', '### Isolated storage-format difference', '',
              'These differences compare the two formats with identical input, phase lookup and FP32 arithmetic. '
              'They therefore isolate storage feedback more directly than the combined error against FP64.', '',
              '| Rank | Maximum absolute output difference, FP16 vs FP32 state | Relative RMS difference vs FP32-state output |',
              '|---|---:|---:|']
    for rank in (1, 4):
        metric = next(x for x in comparison['fp16_vs_fp32_feedback'][str(rank)] if x['dataset'] == 'actual_checkpoint_trace')
        lines.append(f"| {rank} | {metric['max_absolute_output_difference']:.9g} | {100*metric['relative_output_rms_vs_fp32_state']:.6f}% |")
    lines += ['', 'Direct feedback differences are retained in `comparison.json`, separated into synthetic '
              'and checkpoint-input streams. No complete-model '
              'quality evaluation or generated-answer result is added by this experiment.', '',
              '## Next baseline improvement', '',
              'Replace the internal FP32 multiply/add implementation with verified pipelined units in both '
              'controls, then use the same arithmetic latency and channel schedule on both sides of any '
              'compression comparison. This matched storage control is complete; arithmetic-unit optimization '
              'remains a separate implementation task. The 10.39-to-21.77 MHz result should be described as '
              'historical timing development, not the baseline for a new compression or inference claim.', '',
              'Replay commands and the fixed comparison contract are in [README.md](README.md) and '
              '[PROTOCOL.md](PROTOCOL.md).']
    (HERE / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    print('Wrote audited matched baseline report.')


if __name__ == '__main__':
    main()
