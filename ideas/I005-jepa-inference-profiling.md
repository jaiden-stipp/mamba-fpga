# I005 JEPA inference profiling

**Status:** Parked research direction. The September 18, 2026 discussion raised hardware mapping for the context encoder, latent representation, and predictor. The October 7 review prioritized Mamba-3 while the JEPA hardware bottleneck remained open. The profiling plan below was recorded on December 3, 2026. No JEPA implementation or performance result is recorded here.

## Question

For a fixed image or video task, could keeping intermediate embeddings on chip reduce end-to-end inference time at matched task quality? The [I-JEPA paper](https://arxiv.org/abs/2301.08243) describes image representation learning through prediction in embedding space. The [V-JEPA paper](https://arxiv.org/abs/2404.08471) extends feature prediction to video and evaluates downstream tasks using learned features. The exact inference graph depends on the workload. An encoder with a downstream classifier and an encoder-plus-predictor task can exercise different operators.

## First experiment

1. Select one released checkpoint and one downstream evaluation. Freeze input size, checkpoint revision, and the task metric for that evaluation.
2. Profile the actual inference graph on a standard software runtime. Record which modules execute, per-stage time, intermediate tensor sizes, peak memory, and end-to-end latency at batch one and one larger batch. Keep preprocessing and any host transfers in the end-to-end budget.
3. Choose an RTL target only if profiling identifies a repeated operator or transfer that contributes enough time to justify a separate datapath. For a dense operation, compare an optimized software path and the [conventional INT8 mapping](../architecture/int8-systolic-baseline.md) where the numeric contract permits it. Test the end-to-end task metric after changing precision or caching behavior.

Keep the direction parked if the candidate stage is small, buffering exceeds practical on-chip capacity, or an optimized baseline already avoids the transfer. Latent prediction motivates the study. The profile must establish the hardware opportunity for the chosen task.
