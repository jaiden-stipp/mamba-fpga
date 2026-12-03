# Matched persistent-state baseline

## Question and scope

What storage, implementation-cost and numerical-error tradeoffs arise when the
latest E001 recurrent tile stores its main state in FP16 versus FP32, with the
same FP32 arithmetic and issue schedule?

The 10.39 MHz implementation remains a historical starting point. Both new
controls use the cumulative `state_widen_stage` architecture from `e6848e7`.
This removes unequal pipeline optimization as a confound in the storage study.
It does not establish that the existing combinational FP32 operators are a
competitive arithmetic implementation, or provide a GPU/inference baseline.

## Controlled variables

- Same parameterized RTL source, clocks, geometry, coefficients, phase policy,
  FP32 functions, arithmetic association, input order, and pipeline stages.
- N=128, P=8. Simulate rank 1 and rank 4. Synthesize rank 1 only.
- Persistent main state is either 16 bits or 32 bits. The read lane is FP32 in
  both. The FP16 case widens on read and rounds on write; FP32 feeds back the
  complete updated FP32 value. Current readout precedes storage rounding.
- A fixed 32-bit verification output carries the stored code in both controls.
  Its upper 16 bits must be zero for FP16. Both controls therefore have the
  same port widths. The old design exposed only 16 bits on that debug output;
  the newly compiled FP16 result must not be substituted into historical reports.
- FP16 main-state payload is 2 KiB/tile and FP32 is 4 KiB/tile. Additional caches,
  pipeline buffers, and physical RAM allocation must be reported separately.

## Verification gates

Keep the original `regression.py`, FP32 functions and historical evidence intact.
Generate the original 96,112 primitive vectors using seed `0xe001f032`, and run
the unchanged primitive testbench (384,448 comparisons).

For both storage widths, replay the same 64 tokens per rank: 32 synthetic tokens
and 32 frozen checkpoint-input tokens, with reset between the two streams.
Preserve the tag/reset, input-pause, output-stall and collision checks.

FP16 must match all seven original stimulus/golden files byte-for-byte and every
historical exported value and cycle. The only CSV formatting change is zero
padding the stored-code debug field to 32 bits.

FP32 uses a separate NumPy state-feedback oracle with explicit float32
multiply/add operations. Its five stimulus/ROM files must match FP16 exactly.
Its state and output goldens are intentionally different. Check every update and
stored code exactly. Preserve the first mismatch and stop on failure. Deliberate
golden corruption must fail each width/rank case with one error.

Compare output error against the same FP64 recurrence and true trigonometry of
the accumulated 16-bit phase. This uses supplied quantized increments and frozen
upstream inputs; it is not an evaluation of complete-model answer quality.

## Matched synthesis

Use Quartus Lite 18.1, Cyclone IV EP4CE115F29C7, FAST_FIT, and the retained 20 ns
clock constraint. Keep non-clock I/O virtual. Use explicit fitter seeds 1, 2, 3
for each width, with no seed selection or timing-constraint relaxation.

Within each pair, the QSF differs only in STATE_BITS. Across seeds, it differs
only in SEED. Both use identical SDC and source files. Retain build status,
source/configuration hashes, vendor reports, all seed results, and median/range.
Three seeds describe implementation variation; they are not confidence intervals.

Report worst-corner restricted Fmax estimate, worst setup slack, total cycles,
LEs, registers, nine-bit multiplier elements, logical memory bits, and physical
M9K allocation. Compare at the same intended clock as well as each estimated
maximum. Both formats may fail 50 MHz; successful compilation is not timing closure.

No physical FPGA operation, power measurement, native GPU speed, concurrency
gain, or complete-model inference speedup is established by this experiment.
