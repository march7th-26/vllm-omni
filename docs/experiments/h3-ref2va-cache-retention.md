# MiniMax-H3 Ref2VA cache retention experiment

This branch packages three tested patches on top of
`a13644b392cdd1cbaa18f062b1cd3985b74daeac`. It is an experimental distribution
branch, not a claim of validation for every workload or platform.

## Enable the tested combination

Ensure the service imports this checkout, then set these variables in the
actual service process environment and restart the service:

```bash
export H3_REQUEST_END_CACHE_POLICY=retain
export H3_PREDECODE_CACHE_POLICY=retain
# Run your existing Ref2VA service launcher with the same model and options.
```

When starting through `docker exec`, pass both variables with `-e`; exporting
them only in the host shell does not automatically configure the container.
The original service and request scripts are unchanged and are not included
in this commit.

The changes are:

1. Reuse the resident reference KV pool and concatenation scratch storage
   across compatible requests. Each request writes new data; previous request
   KV values are not reused. This code path has no additional environment switch.
2. Read `H3_REQUEST_END_CACHE_POLICY` at the normal request output cleanup.
3. Read `H3_PREDECODE_CACHE_POLICY` at the normal `decode()` entry.

Both policy variables accept `release` (default) or `retain`. Retention is
conditional: allocator idle cache (`reserved - allocated`) must be at most
8 GiB and device free memory at least 16 GiB. Otherwise the existing release
path runs. Failure to read the pre-policy metrics also forces release.
These thresholds are fixed experimental constants, not proven optimal limits.
The policy skips cleanup conditionally; it does not trim cache to an exact size.

Check `Ref2VA buffer reuse hit`, `Request-end cache`, and `Pre-decode cache`
messages. `policy=retain` with `action=release` means the guard rejected retention.
Buffer reuse hits are expected on subsequent compatible requests.

Setting both policies to `release` restores the original behavior at those
two cleanup points, but does not disable the separate KV/scratch reuse change.
Return to the base commit to remove all three changes.

## Measured scope

Ascend 950, eight NPUs, MiniMax-H3 Ref2VA, case1 (four seconds, one reference
image, no reference audio), seed 580331635, eight complete denoising steps.
The configuration used MXFP8 DiT, RainFusion mix precision and sparsity 0.8,
USP 8 / ring 1, text encoder TP 8, VAE tile parallelism 8, NPU-resident
reference KV with refresh interval 8, and the
`minimax_h3_turbo_v4_step600_ema.safetensors` adapter at scale 1.
The service used `expandable_segments:True`, the diffusion stage timer and
`PROFILING_MODE=dynamic`. No msprof capture ran during the timed interleaved trial.
The base image was `quay.io/ascend/vllm-omni:v0.33.0rc1-a5` and the launcher
specified `HCCL_ALGO='AllGather:Sole{level0=Mesh}'`.

Both A and B enabled KV/scratch reuse and request-end retention.
Only pre-decode policy differed: A released, B conditionally retained.
Each round restarted the service, warmed up once, then measured three requests.

| Round | E2E measurements (seconds) | Mean (seconds) |
| --- | --- | --- |
| A1 | 29.760876, 29.295156, 29.871074 | 29.642369 |
| B1 | 28.528209, 28.634437, 28.819952 | 28.660866 |
| A2 | 29.424665, 29.748135, 29.741751 | 29.638184 |
| B2 | 28.247927, 29.019662, 28.850154 | 28.705914 |

Pairwise reductions were 3.31% and 3.15%; pooled E2E decreased from 29.640276
to 28.683390 seconds (3.23%). Rank 0 mean decode time decreased from 2.936067
to 2.070800 seconds. All twelve measured videos had identical SHA256, and
all B pre-decode decisions retained cache. This is the incremental benefit of
pre-decode retention with the other two changes already enabled, not the
combined improvement over the unmodified base commit.

An earlier three-request-per-policy trial measured a 3.27% E2E reduction.
Its sampled device-memory maxima were 70,930 MB for A and 70,731 MB for B;
sampling does not establish the instantaneous peak. Five B tail traces were
usable and showed no physical allocation/release calls; three exported DBs
lacked required tables, so eight-card trace validation is incomplete.

Request-end retention alone removed early text-encoding physical allocations,
but its earlier comparison did not show a meaningful mean E2E improvement.
Other cases, changing shapes, concurrency, memory pressure and long-running
service behavior still require validation. The two-round sequential A/B
repetition is not a randomized or broad statistical performance guarantee.

All four interleaved rounds explicitly selected the same Gloo network interface
after automatic selection failed during earlier startups. Use an interface
valid on your own host; do not copy another server's interface name. This is
an environment setting, not part of these patches.
