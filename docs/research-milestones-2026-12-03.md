# Mamba-3 research milestones through December 3, 2026

This retrospective records when the work was available or discussed. The linked experiment files contain the technical evidence.

| Date | Milestone | Evidence and scope |
| --- | --- | --- |
| Nov 8 | The showcase abstract described the recurrent RTL prototype and its first timing iterations. | The [timing log](../experiments/001-phase-precision/pipeline/TIMING_LOOP.md) records bit-exact simulation and a rise in estimated rank-1 Fmax from 10.39 to 21.77 MHz across pipeline revisions. The complete tile still needed board validation. |
| Nov 20 | The matched state-storage comparison was available alongside the work-in-progress showcase materials. | The [matched baseline report](../experiments/001-phase-precision/pipeline/matched_state_baseline/REPORT.md) compares FP16 and FP32 storage with the same RTL schedule and FP32 arithmetic. FP16 halves the main-state payload and reduces fitted RAM blocks from 11 to 9. Both formats take 1,468 cycles per tile and token. The ranges of estimated clock frequencies overlap across the three fitter seeds. |
| Nov 23 | A project review was proposed to discuss the prototype and future work. | The next hardware question was how to pipeline the internally combinational FP32 operators. The [arithmetic limit note](../experiments/001-phase-precision/pipeline/ARITHMETIC_LIMIT.md) identifies the critical path and the effect of arithmetic latency on scheduling. |
| Dec 2 | The application topic was raised for follow-up. | Application selection remains open. The existing RTL evidence covers a recurrent tile receiving prepared model inputs. An application study also needs a task, a quality measure, and an end-to-end comparison. |

## Next experiment

Use the matched FP16 and FP32 controls to evaluate pipelined FP32 arithmetic. Preserve the specified rounding and operation order, track valid signals and state addresses through the added stages, and rerun the bit-exact regression before comparing fitted timing, cycle counts, and FPGA resources. Report the clock constraint and whether it was met. Physical validation requires a board wrapper and replay of known inputs and outputs.

For the application decision, select a sequence task where retained context matters and define how to score it before running comparisons. Measure quality with the complete model and account for input preparation, transfers, and the remaining layers when reporting latency. Keep task quality, tile correctness, and system performance as separate measurements.
