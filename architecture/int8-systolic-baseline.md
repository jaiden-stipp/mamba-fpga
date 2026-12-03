# INT8 systolic array baseline

The July 3, 2026 discussion proposed a small RTL systolic array for INT8 matrix multiplication. The August 14 and September 1 follow-ups kept it as a conventional baseline for studying specialized ML hardware. The September 15 reading notes examined LightMamba, FastMamba, and LowRank-SSM to narrow the research question. This retrospective records that design choice and defines the comparison to build. Implementation and measurements remain open.

## Workload and reference

Start with a parameterized array of multiply-accumulate cells. Feed signed INT8 operands, accumulate into signed INT32, and define the supported reduction length so the reference can reject overflowing configurations. Verify a single matrix product against an integer software reference before mapping a representative projection from a small model. Include full and partial tiles, negative inputs, stalls at the interface, and reset between transactions.

Measure cycles per completed projection, sustained throughput, memory traffic, and FPGA resource use. Include operand loading, partial-tile overhead, and output draining. Synthesize with an explicit clock target and report timing slack alongside the frequency estimate. Apply the same input shapes, arithmetic contract, and resource budget to any competing mapping of the projection.

## How it fits the accelerator study

The September reading notes separate dense projection, recurrent-state traffic, and specialized elementwise operations. LightMamba and FastMamba motivated separate datapaths for parts of the block. LowRank-SSM highlighted how projection bandwidth and the implementation of factorized projections can shape performance. The [October literature review](../literature/review-2026-10-22.md) records the paper versions and scope of that follow-up search.

Use the array as a dense-projection baseline. A comparison against the [E001 recurrent tile](../experiments/001-phase-precision/pipeline/README.md) requires the same useful work at a common boundary, such as an entire block with explicit costs for rotation, state reads and writes, conversions, and other non-GEMM operations. Comparing the array's peak MAC rate with the tile's clock estimate would answer a different question.
