# E001 matched FP32-state baseline

A new **uncompressed FP32-state control** uses the same cumulative E001 pipeline as the FP16 candidate. This is a stronger storage-format comparison than contrasting the latest pipeline with the original 10.39 MHz development implementation. Historical sources and evidence remain unchanged.

The arithmetic functions remain combinational internally. This experiment does not establish a competitive pipelined-FPU baseline, physical FPGA operation, or complete-model acceleration.

## Matched synthesis results

Rank 1, N=128, P=8; Quartus Lite 18.1, EP4CE115F29C7, FAST_FIT, 20 ns clock constraint, virtual non-clock I/O. Each format has explicit fitter seeds **1, 2, 3**. Entries with a range show the median followed by the minimum and maximum. These are not confidence intervals.

| Metric | FP32-state control | FP16-state candidate |
|---|---:|---:|
| Main-state payload per tile | 4,096 bytes | 2,048 bytes |
| Unstalled cycles per tile/token | 1,468 | 1,468 |
| Worst-corner Fmax estimate (MHz) | 21.03 (20.98 to 21.35) | 21.67 (21.28 to 22.00) |
| Worst setup slack at 50 MHz (ns) | -27.544 (-27.657 to -26.849) | -26.144 (-27.003 to -25.454) |
| Logic elements | 28,237 (28,233 to 28,257) | 28,690 (28,654 to 28,691) |
| Registers | 2,924 | 2,879 |
| Nine-bit multiplier elements | 105 | 105 |
| Logical memory bits, all inferred memories | 62,592 | 46,208 |
| Physical M9K blocks | 11 | 9 |
| Allocated M9K bits | 101,376 | 82,944 |
| Fitted virtual pins | 463 | 463 |

FP32: 0/3 routed implementations meet the 50 MHz setup target.

FP16: 0/3 routed implementations meet the 50 MHz setup target.

### Every seed

| State | Seed | Fmax MHz | Worst setup ns | LEs | Registers | M9Ks |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 21.03 | -27.544 | 28,237 | 2,924 | 11 |
| FP32 | 2 | 20.98 | -27.657 | 28,233 | 2,924 | 11 |
| FP32 | 3 | 21.35 | -26.849 | 28,257 | 2,924 | 11 |
| FP16 | 1 | 21.28 | -27.003 | 28,654 | 2,879 | 9 |
| FP16 | 2 | 21.67 | -26.144 | 28,691 | 2,879 | 9 |
| FP16 | 3 | 22.00 | -25.454 | 28,690 | 2,879 | 9 |

## What this establishes

- FP16 halves the **main-state payload**, while additional caches, buffers and physical RAM allocation remain separately counted.
- At a common valid clock, both designs have the same measured cycle schedule. State compression alone does not reduce cycles per token in this resident-memory prototype.
- The controls use identical FP32 arithmetic, register boundaries, issue order and source files. STATE_BITS changes the persistent representation and its read/write conversions.
- Each same-seed pair has identical SDC and QSF apart from STATE_BITS. No clock relaxation, multicycle exception, or best-seed selection is introduced.
- Both new controls expose a 32-bit stored-code verification port, zero padded for FP16. The historical design exposed 16 bits, so its old timing point must not be substituted for the newly compiled FP16 control.

The Fmax ranges overlap. These runs do not support a robust clock-frequency advantage from FP16 storage alone. The directly established benefit is the reduced main-state payload, with the measured RAM, logic and numerical costs shown here.

## Exact verification

Seed **0xe001f032**. The unchanged primitive suite passes **96,112 vectors / 384,448 comparisons**, including every FP16 bit pattern. Each storage width separately passes rank 1 and rank 4: **131,072 state writes and 2,560 outputs per width**, with zero error against its own exact reference.

The FP16 candidate reproduces the historical golden files byte-for-byte and every exported numeric value and cycle. FP32 feedback uses independently calculated NumPy expected results in [reference.py](reference.py). Removing FP16 feedback rounding intentionally changes later values; the original oracle was not loosened. The first output token after each reset agrees across formats, and later outputs differ, confirming that the feedback distinction is exercised.

Each case retains input pauses, output backpressure, reset-in-flight and alignment checks. A deliberately corrupted expected code fails each width/rank case with one error. [First mismatch record](evidence/first_mismatch.json): no candidate numerical mismatch.

Read the [PASS/FAIL log](evidence/PASS_FAIL.log), [simulation summary](evidence/summary.json), [source hashes](inputs.json), and [audited comparison](comparison.json).

## Separate higher-precision error

Actual checkpoint-input half of the existing trace, 32 tokens per rank. Error is relative to FP64 state feedback and true trigonometry of the accumulated 16-bit phase, using the same supplied increments and frozen upstream activations. These are block-output errors, not model accuracy.

| Rank | State | Maximum absolute output error vs FP64 | Relative RMS output error vs FP64 |
|---|---|---:|---:|
| 1 | FP32 | 0.0343704651 | 0.256732% |
| 1 | FP16 | 0.0344715546 | 0.256661% |
| 4 | FP32 | 0.0839651117 | 0.663762% |
| 4 | FP16 | 0.0848789701 | 0.664103% |

### Isolated storage-format difference

These differences compare the two formats with identical input, phase lookup and FP32 arithmetic. They therefore isolate storage feedback more directly than the combined error against FP64.

| Rank | Maximum absolute output difference, FP16 vs FP32 state | Relative RMS difference vs FP32-state output |
|---|---:|---:|
| 1 | 0.000769615173 | 0.006514% |
| 4 | 0.00101852417 | 0.009089% |

Direct feedback differences are retained in `comparison.json`, separated into synthetic and checkpoint-input streams. No complete-model quality evaluation or generated-answer result is added by this experiment.

## Next baseline improvement

Replace the internal FP32 multiply/add implementation with verified pipelined units in both controls, then use the same arithmetic latency and channel schedule on both sides of any compression comparison. This matched storage control is complete; arithmetic-unit optimization remains a separate implementation task. The 10.39-to-21.77 MHz result should be described as historical timing development, not the baseline for a new compression or inference claim.

Replay commands and the fixed comparison contract are in [README.md](README.md) and [PROTOCOL.md](PROTOCOL.md).
