# I006 Biology and chemistry application screen

**Status:** Application selection is open. The October 7, 2026 discussion raised biology and chemistry as broad possibilities that needed a specific application and bottleneck. The December 2 follow-up left the application unnamed. The two workloads below are December 3 screening proposals.

| Candidate | Reference task and quality metric | Hardware question |
| --- | --- | --- |
| Microscopy image analysis | Segment individual nuclei on the annotated [BBBC038 microscopy benchmark](https://bbbc.broadinstitute.org/BBBC038). Score predicted instances against reference masks on held-out images. | Do overlapping image tiles and feature-map transfers account for enough execution time to justify on-chip buffering in a small segmentation model? |
| Materials property prediction | Predict experimental band gaps on [Matbench `matbench_expt_gap`](https://hackingmaterials.lbl.gov/automatminer/datasets.html). Use the prescribed folds and report mean absolute error in eV. | Can a batched inference implementation save time after including composition featurization and host transfers? Profile those costs before selecting an FPGA kernel. |

## Decision before implementation

Run one reproducible software baseline for the selected workload. Freeze the evaluation split and quality tolerance before changing the model or numeric format. Measure preprocessing, model execution, and postprocessing separately, then report total latency and throughput. Advance only if a repeatable bottleneck maps to a bounded RTL block and the potential savings survive the full execution budget.

The existing [Mamba-3 RTL](../experiments/001-phase-precision/pipeline/README.md) supplies experience with bit-accurate verification and memory scheduling. Reusing its datapath depends on measuring a suitable operator in the selected application. These candidates have no local accuracy, FPGA, or latency measurements yet.
