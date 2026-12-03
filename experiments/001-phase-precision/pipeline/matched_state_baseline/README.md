# Matched FP32-state baseline for E001

This experiment compares FP16 and FP32 persistent main state using **the same
latest E001 pipeline**, rather than comparing an improved pipeline against the
original 10.39 MHz development version. Read [the protocol](PROTOCOL.md).

The original implementation and all historical evidence remain unchanged.
`STATE_BITS` is a compile-time parameter of the shared [core](rtl/mamba3_recurrent_tile.sv).
Both widths retain FP32 multiply/add operations, the same register boundaries,
the same issue order and the same token schedule. A fixed-width verification
port exposes the stored code without changing the public port widths between
the two new controls.

The FP16 case must reproduce the original golden files and every exported
value/cycle. The FP32 case receives separately generated exact NumPy goldens,
because removing persistent FP16 rounding changes its feedback. This is a
different specified state format, not an error-tolerance adjustment. Neither
candidate is compared against RTL-derived expected values.

## Replay

From the repository root, using the existing NumPy environment:

```powershell
python experiments/001-phase-precision/pipeline/matched_state_baseline/run_experiment.py regression
python experiments/001-phase-precision/pipeline/matched_state_baseline/run_experiment.py synthesis --jobs 2
python experiments/001-phase-precision/pipeline/matched_state_baseline/analyze.py
```

ModelSim may need execution outside the filesystem sandbox because of the
installed legacy runtime. Quartus builds use three explicit fitter seeds per
format and keep databases and programming files in ignored `.artifacts/`.
Nothing programs the board. Vendor reports and exact simulation evidence are
retained in this experiment folder.

Read `evidence/PASS_FAIL.log` for regression status, `comparison.json` for the
audited comparison, and `REPORT.md` for interpretation once all builds complete.

This is a stronger **storage-format control**. The existing FP32 arithmetic is
still combinational internally. A competitive pipelined-arithmetic baseline,
physical operation, complete-model quality and inference acceleration remain
separate milestones.
