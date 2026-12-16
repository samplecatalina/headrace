# Headrace

A single-GPU LLM inference engine: continuous batching, paged KV cache, radix prefix cache, chunked prefill, CPU-GPU overlap scheduling, CUDA Graph decode, fused operators, a C++ scheduling core, and two-model speculative decoding.

Written from [mini-sglang](https://github.com/sgl-project/mini-sglang) (pinned at `9a91cfa`), re-implementing its scheduling features and measuring each with an ablation; the C++ core and speculative decoding have no counterpart in it. `docs/design.md` has the design and where it differs from the blueprint; `docs/optimization-log.md` has every measurement next to the prediction written before it, including the ones that were wrong.

**Name.** A headrace is the channel that feeds a mill wheel at the rate the wheel can take, which is the job admission against a KV block budget does here. The repository was named `mini-serve` until October 2026; links to the old name redirect. Only the repository name changed:

- The Python package is still `miniserve`, the C++ core `minicore`, the Docker image `miniserve-dev` and its cache volume `miniserve-cache`; every command below is unchanged.
- `docs/design.md` still says mini-serve.
- Files under `results/` and `profiling/` carry the earlier name (for example the `miniserve` and `miniserve-fused` arm labels in the comparison CSVs). They are recorded measurements and are not rewritten.

## Status

M0–M10 are complete (tags `v1.0`, `v1.1-m6`, `v1.2-m7`, `v1.3-m8`, `v1.4-m9`, `v1.5-m10`). Measurements since M9 are on an H800 PCIe (80 GB); the L40S, H100 and development-GPU results remain below, each labeled with its platform. The H800 cells whose result the GPU clock could change (marked † below) were rerun on a second, cooler instance of the same model, together with timelines for three explanations that had rested on inference; both instances' values are shown.

- **Implemented and ablated**: continuous batching over a paged KV cache (16-token blocks), admission against a block budget with preemption, radix prefix cache, chunked prefill mixed with decode, decode CUDA Graphs, one-step-lag overlap scheduling, three scheduling policies, GPU-side sampling, an OpenAI-compatible server with streaming; a C++ core for block accounting, block-table packing and the prefix tree; two-model speculative decoding with greedy verification.
- **Implemented, not the default**: the fused operators (`--fused-ops`): FlashInfer's RMSNorm, fused residual-add + RMSNorm, rotary embedding and SiLU-and-multiply, with Q/K/V and gate/up each one GEMM — the operators the blueprint uses. They are faster on every workload measured (below) and pass the correctness anchor within its tolerance; they stay off by default so that the default path is the one bitwise equal to transformers. The C++ core is selected with `--block-backend cpp`. It halves the host path but changes nothing end to end in the default configuration, where overlap already hides the host path; under eviction pressure it is 27.8% faster on the H800 at 80 GB (8.6% on the L40S node). The Python reference stays the default.
- **Designed, not implemented**: rejection sampling for speculative decoding at temperature > 0 (only greedy verification exists); speculative decoding in the HTTP server (it runs through the engine-level harness).
- **Workload study**: a deep-research agent (DR-Tulu-8B) recorded against the server and replayed on an H800 — how much of its context the prefix cache keeps across tool calls as the pool fills, what its first tokens wait for, and which of its text a small draft model gets accepted on: `docs/agent-workload.md`.
- **Open work**: listed at the end of `docs/design.md`.

## Results

Every number below links to a row under `results/`; Qwen3-0.6B in BF16 unless stated. Predictions, misses and the reasoning behind each number are in `docs/optimization-log.md`.

### H800 PCIe 80 GB (primary platform)

A rented instance with a measured copy bandwidth of 1,846.8 GB/s and a BF16 GEMM rate of 479.4 TFLOP/s (2.82× and 2.52× the L40S; `results/h800/m9_1_roofline.csv`), but an SM clock capped at 1,755 MHz, against about 2,460–2,520 MHz on the L40S at light load. Paths held up by many small kernels gain little from the bandwidth. Every comparison ran with its arms alternating in one boot of one instance. During the 80 GB runs the GPU reported thermal slowdown in most heavy runs; ratios within a run stand, and the cells where the arms' clock difference could change the conclusion are marked †.

Those cells were rerun on a second instance with no thermal slowdown. The two instances are not interchangeable, even for ratios. They share the CPU model and the copy bandwidth (1,846.4 against 1,846.8 GB/s), and this engine's throughput on the pre-merge check's GPU-bound loads differs by 0.5–2.7% (`results/h800/m10_1_gate_formal.*.json`). But the second instance runs the same pure-Python benchmark under the same interpreter 1.74× faster, and a BF16 GEMM of size 8,192 12% faster (`results/h800/m10_retest_pybench.json`, `m10_retest_roofline.csv`). A 0.6B comparison rerun on both as a bridge moved by 1.3% at concurrency 32, from a tie (1.006) to a lead (1.019; `results/h800/m10_2_bridge_serving_06b.csv`). That is enough to change its reading, so the second instance's values sit beside the first's instead of replacing them. They differ where the clock or the host's speed decides the result.

#### Workloads sized for the 80 GB card

**Against sglang 0.5.10 over HTTP** (genai-bench, 1,024-token prompts, 256 output tokens; this engine ÷ sglang, 5-round medians; `results/h800/m10_2_serving_{06b,8b}.csv`):

| Concurrency | 0.6B fused | 0.6B reference operators | 8B fused | 8B fused, second instance | 8B reference operators |
|---|---|---|---|---|---|
| 1 | 0.889 | 0.411 | 0.944 | — | 0.722 |
| 32 | 1.006 (tie) | 0.662 | 1.049 | — | 0.831 |
| 256 | **1.282** | 0.976 | 1.008 (tie) † | **1.123** | 0.803 |
| 512 | 1.187 | 0.919 | 0.916 † | 0.884 | 0.728 |
| 1,024 | 1.008 (tie) | 0.758 | 0.881 † | 0.886 | 0.709 |

With `--fused-ops`, 0.6B serves 340.7 / 3,946.5 / 6,940.6 output tok/s at concurrency 1 / 32 / 256, with a TTFT p50 of 169.4 ms at 256 against sglang's 1,680.3 ms. At 512 and 1,024 more requests are in flight than the 592,784-token pool can carry to completion. This engine admits a request when its prompt plus one token fits and preempts when the pool runs out; sglang estimates each request's remaining length and backs off after each retraction. At 1,024 on 0.6B and at 512 and 1,024 on 8B this engine preempts 3.6–5.8× as often as sglang retracts; at 512 on 0.6B the counts are about equal (this engine's in `results/h800/m10_2_serving_*.csv`, sglang's read from its server logs into `m10_2_sglang_retractions.csv`). † On the first instance this engine's arm ran 6–10% lower clocks than sglang's, under thermal slowdown. The second instance ran with no thermal slowdown, both arms at the power cap and this engine's 4–6% lower (`results/h800/m10_2_retest_serving_8b.csv`). There the tie at 256 is a 12% lead, and the deficits at 512 and 1,024 are both about 12%. So on a card that does not throttle, 8B fused is ahead of sglang while the pool holds every request in flight, and on both instances it is behind once the pool cannot. Also on the second instance, 0.6B fused at 1,024 is 0.918 of sglang with its default attention backend (1.006 on the first; `m10_2_retest_serving_06b.csv`).

On 8B at 256 the reference operators reach 0.803 of sglang, against 1.008 fused. An 8B decode step from first kernel to last takes 1.28× as long on them as on the fused operators at batch 256 (`profiling/h800/m10_2_decode256_8b_fused_{off,on}.nsys-rep`, second instance), against 1.40× at batch 8 (`profiling/h800/m10_10_8B_decode8_fused_{off,on}_nodes.nsys-rep`). Of the difference in GPU time at 256, 81% is unfused elementwise kernels, 17% unmerged GEMMs and 2% attention, so the saving is still in the small kernels. It shrinks relative to the step because attention, the same on both paths, grows from 6% to 42% of the reference step's kernel time.

**Features at 80 GB** (`results/h800/m10_3_*`, `m10_8_*`, `m10_9_*`, `m10_10_*`, `m10_7_*`):

| Feature | Effect |
|---|---|
| Overlap scheduling | +44% / +58% / +58% throughput at concurrency 256 / 512 / 1,024 (0.6B), +20% (8B): the largest single feature on this card. It needs CUDA Graphs first: with graphs off it gains −2% to +2% at small caps |
| Decode CUDA Graphs | +219% with one request running, +0.8% at 1,024 (0.6B, engine level); over HTTP −0.6% at concurrency 512, where a batch of about 394 runs as a 512-row graph |
| Fused operators | +122% / +89% / +49% (0.6B) and +37% / +32% / +28% (8B) at caps 8 / 32 / 128, two to three times the L40S gain: GEMMs run 1.8–2.6× faster than on the L40S, the 1,400–1,850 small kernels of an unfused step 1.4× slower |
| Chunked prefill | TTFT p50 −93% at concurrency 256 (both models). A burst of 1,160 prompts: ITL p99 1,731 → 30 ms with 2,048-token chunks at equal throughput; 512-token chunks halve throughput on this card |
| Radix prefix cache | 2.74× throughput on groups of 8 requests sharing 1,024-token prefixes, all of it skipped prefill (2.77× when the load fits without the cache) |
| Cache-aware admission | +36% at a load 5.2× the pool, +5.6% at 1.1×, −2.2% at 0.32× (cap 1,024); on the second instance +1.4% at 0.80× and a tie at 0.60×. At 1.1× the gain is in decode attention (decode steps 12% shorter), not in fewer prefill steps |

**C++ core** (`results/h800/m10_4_*`): host path per step at batch 248 / 512 / 1,024 3.552 / 7.181 / 14.331 ms in Python, 1.831 / 3.666 / 7.296 ms in C++, linear in batch; end to end a tie at every cap; **+27.8%** under eviction pressure.

**Speculative decoding**, Qwen3-8B target, 0.6B draft, fused (`results/h800/m10_5_*`): 1.58× → 1.03× → 0.64× on MT-Bench and 1.77× → 1.07× → 0.89× on random prompts at caps 1 / 64 / 256, crossing 1 at cap 128 on both. Four 0.6B draft forwards cost 0.81 of one 8B verify, half the possible gain. Against a plain engine without radix and overlap (what the speculative path gives up) it is 0.84× on MT-Bench at 256. Inside sglang (`results/h800/m10_12_*`): this engine's two-model path is 0.98–1.12× sglang's at one request and 1.26–1.44× at 64. At the same γ = 4 and cap 64, about two thirds of this engine's shorter round is GPU work, mostly sglang's 30% longer verify forward, and one third host time (`profiling/h800/m10_12_round_*_c64.nsys-rep`). sglang's EAGLE-3 is 20–31% faster than its own two-model path on MT-Bench and faster than this engine's up to a cap of 16. The 32-token tree is the best shape at caps 1–8 (2.35× at one request), (3, 4, 8) at 32. At 32 the 32-token tree is 0.82× the plain engine; on the second instance it is still below 1 (0.89×) at 60 °C, held down by the power cap instead of heat (`results/h800/m10_12_retest_tree.csv`).

**Against the blueprint** (`results/h800/m10_6_bp_*`, fused, caps 256 / 1,024): 1.52 / 1.57 on unique prompts, 1.48 / 1.35 on chat, 1.03 / 1.02 on a mixed workload, with no preemptions on either side. At large batches the blueprint's GPU is less busy (258.6 against 306.9 W) and its throughput stops rising with batch. A timeline shows its host side holding it back: at cap 1,024 its GPU is busy 50% of the measured window against 89% here, and at 256 it sits fully idle for 2.2 ms between decode steps against 0.06 ms (`profiling/h800/m10_6_{bp,ours}_timeline_unique_c*.nsys-rep`). Its source points to per-request host calls at page size 1; the timeline does not attribute host time to individual calls. The lead therefore depends on host speed. On the second instance, whose Python runs 1.74× faster, the blueprint runs 16.5% faster than on the first at nearly the same GPU clock (1,712 against 1,701 MHz), and unique at 1,024 becomes 1.497 fused and 0.940 without fused operators (1.569 and a tie on the first; `results/h800/m10_6_retest_bp_unique_c1024*.csv`). This engine's harness empties the prefix cache before each timed run and the blueprint's does not on unique prompts; emptying it too makes the blueprint 3–11% faster (`results/h800/m10_6_bp_cache_*.csv`), not enough to close the gap.

**Memory traffic** (timing inference; the container refuses performance counters; `results/h800/m10_11_*`): a shared-prefix decode attention processes its logical KV bytes at 1.8–2.1× the measured copy bandwidth while unshared layouts run exactly at it, so the shared blocks are served from L2; the saving is 1.9× against 4.1× on the development GPU. 8B projection GEMMs run at 91–97% of the copy bandwidth at batch 1.

#### Same workloads as the earlier platforms

- Over HTTP against sglang (`results/h800/m9_2_serving.csv`): reference operators 0.408 / 0.659 / 1.024 at concurrency 1 / 32 / 256, fused 0.888 / 1.007 (tie) / 1.294.
- Ablations (`results/h800/m9_3_*`): CUDA Graphs +108.5% / +11.0% at concurrency 32 / 256, overlap +21.4% / +47.3%, chunked prefill TTFT p50 −73.7% / −93.4%.
- C++ core (`results/h800/m9_4_*`): host path at batch 248 3.597 → 1.786 ms; end to end a tie; +20.8% under eviction pressure.
- Against the blueprint, 32k-token pool (`results/h800/m9_6_bp_*`, fused): chat 3.643, chat128 1.566, unique 0.921.
- Speculative decoding on MT-Bench (`results/h800/m9_5_*`, fused): 1.571× at cap 1 → 1.053× at cap 64.

### Development GPU (RTX 4060 Laptop)

Engine-level measurements on an RTX 4060 Laptop GPU (Qwen3-0.6B, BF16, 32k-token KV pool; median of 3 runs; rows in `results/rtx4060-laptop/`):

| Change | Workload | Result |
|---|---|---|
| Radix prefix cache | 64 requests at once, 8 groups sharing 1024-token prefixes | 1487 vs 409 output tok/s; TTFT p50 1.24 vs 4.63 s |
| Radix prefix cache | same, 4 req/s | TTFT p50 31 vs 74 ms |
| Chunked prefill, 512-token chunks | 4 req/s, 8 long (3072-token) prompts among 64 | ITL p99 45 vs 61 ms, ITL max 48 vs 466 ms |
| Chunked prefill, 512-token chunks | 64 × 1088-token prompts at once | ITL p99 47 vs 615 ms; 535 vs 420 output tok/s |
| CUDA Graph decode | 4 × 1088-token prompts at once, 256 output tokens | ITL p50 10.1 vs 19.6 ms; 362 vs 194 output tok/s |
| CUDA Graph decode | 4 req/s, 8 long prompts among 64 | ITL p50 8.6 vs 19.8 ms, ITL p99 30 vs 124 ms |
| CUDA Graph decode | 64 × 1088-token prompts at once | 538 vs 475 output tok/s |
| Overlap scheduling (with CUDA Graphs) | 64 × 1088-token prompts at once | 543 vs 528 output tok/s |
| Overlap scheduling (with CUDA Graphs) | 4 × 1088-token prompts at once, 256 output tokens | 364 vs 358 output tok/s; TTFT p50 238 vs 229 ms |
| Overlap scheduling (without CUDA Graphs) | same | 203 vs 190 output tok/s |
| Cache-aware admission vs FCFS | 128 requests at once, 16 groups sharing 512-token prefixes, 25% with 512-token outputs; 8k-token KV pool | 1136 vs 894 output tok/s; mean latency 6.8 vs 8.9 s |
| Shortest-job-first vs FCFS | same | mean latency 5.2 vs 8.9 s, short requests 1.9 vs 7.2 s; long-request p99 21.3 vs 22.3 s |
| Any policy | same, 16k-token KV pool | throughput within 4% of FCFS: the pool holds the queue, order stops mattering |
| Overlap scheduling (with CUDA Graphs) | 4 req/s, 8 long prompts among 64 | ITL p50 8.55 vs 8.73 ms, ITL p99 27 vs 29 ms; TTFT p50 39 vs 31 ms |

**Against the blueprint**, engine to engine on the same token ids, development GPU, 32k-token pool (`results/rtx4060-laptop/m4_4_*`, `m5x_blueprint_*`):

| Workload | This engine ÷ blueprint | Why |
|---|---|---|
| 256 requests, pool too small to hold them all | 0.656 | Admission against a block budget preempts; 42% more prefill tokens recomputed |
| Same, a quarter of requests 8× longer | 0.759 | Fewer preemptions |
| Shared prefixes, cache emptied before each run | 0.898 | — |
| Short chat answers that stop at end of turn, declared maximum 512 | **1.40** | The blueprint reserves the declared maximum for every request |
| Same requests, declared maximum 128 | 0.815 | Reservation now close to the real length |

The last two rows differ only in the declared maximum: the blueprint's throughput moves 1.72×, this engine's does not.

With `--fused-ops`, rerun in one session (`results/rtx4060-laptop/m7_2_bp_*`): 0.875 / 0.969 / 1.120 / 1.841 / 1.070 for the five rows above. Most of the first row's gap was operators, not admission.

### Earlier platforms: L40S and H100

**Serving benchmark, L40S** (genai-bench over HTTP, 1024-token prompts, 256 output tokens; `results/l40s/m4_2_main.csv`):

| Concurrency | Output tok/s | TTFT p50 | TPOT p50 | Batch the engine formed |
|---|---|---|---|---|
| 1 | 172.5 | 30.1 ms | 4.22 ms | 1.0 |
| 32 | 1,992.8 | 113.2 ms | 11.51 ms | 31.47 |
| 256 | 2,855.9 | 267.2 ms | 61.85 ms | 243.31 |

**Against sglang 0.5.10**, same job, same node, ABBA over three rounds (`results/l40s/m4_2_compare.csv`): 61.6% of its throughput at concurrency 1, 89.9% at 32, **101.7% at 256**. At 256 its TTFT p50 is 1,994.1 ms against 275.7 ms here; its TPOT is lower. The per-step cost of this engine is higher; its scheduler emits first tokens sooner.

**With `--fused-ops`**, the same caliber rerun with three servers rotated in one job (`results/l40s/m7_3_serving.csv`): **95.6% / 104.4% / 112.1%** of sglang at concurrency 1 / 32 / 256 (the reference operators 60.0% / 85.9% / 98.9% in the same job). A 0.6B decode step at batch 8 is 3.42 ms against sglang's 3.31 (5.44 on the reference operators; `profiling/l40s/m7_3_0.6B_decode8_*_nodes.nsys-rep`).

**Ablations on the L40S** (`results/l40s/m4_2_*.csv`):

| Feature | Effect |
|---|---|
| Decode CUDA Graphs | +129.4% throughput at concurrency 32, +0.9% at 256 (host-bound small batches vs a 50 ms GPU step) |
| Overlap scheduling | +14.7% at 32, +26.7% at 256 over HTTP; +5.2% at a batch of 32 offline (the server's own threads add host time to hide) |
| Chunked prefill | TTFT p50 −74.9% at 32 and −88.1% at 256; sustained batch 142.63 → 243.39 |
| Cache-aware admission (shared prefixes, 512 requests) | +43.9% / +30.9% / +30.7% throughput in 41k / 102k / 354k-token pools |
| Shortest-job-first | TTFT p50 −99.4%, p95 +201.8% (40k pool): the median bought with the tail |

**C++ core** (`results/rtx4060-laptop/m5_1_5_*`, `m5_2_*`, `results/l40s/m5_7_*`): host path at batch 248 **1.541 → 0.920 ms** on the development host, 2.894 → 1.890 ms on the L40S node; evicting one block from a 19,172-node prefix tree 5,553 µs (Python) → 804 µs (same algorithm in C++) → 1.0 µs (ordered index). End to end: 4,019.2 vs 4,019.2 tok/s on the L40S with first-come-first-served admission — with CUDA Graphs and overlap the saved host time is off the critical path. With cache-aware admission, 4,096 waiting requests and 786k unique prompt tokens through a 335k-token pool, the tree evicts every step (1.2 ms per eviction in Python, 13 µs in C++) and the C++ backend is **8.6% faster**, 7,768.3 vs 7,154.5 tok/s (`results/l40s/m6_7_radix.csv`, alternated A B C C B A in one job).

**Speculative decoding, Qwen3-8B target / 0.6B draft, L40S** (`results/l40s/m5_5_*`, `m5_6_*`, `m6_5_*`): against the default engine, on random prompts 1.97× with one request running, 1.37× at 8, 1.03× at 32, 0.95× at 64; on MT-Bench 1.73×, 1.45×, 1.15×, 1.02× (best γ at each cap). Acceptance at γ=4 is 0.47–0.54 on MT-Bench and 0.54–0.68 on the random prompts of that sweep — random-token acceptance moves with the prompt set (0.431 on another one of the same shape). In sglang on the same token ids the same algorithm is 13–29% faster (13–24% on MT-Bench): a 0.6B decode step at batch 8 takes 3.31 ms there against 5.43 ms here, 1.73 ms of the difference in unfused elementwise kernels. With `--fused-ops` that reverses (`results/l40s/m7_3_spec_*`): γ=4 gains 24–36%, the two-model path is 2–17% faster than sglang's, and the best speedup over the plain engine becomes 2.35× / 1.06× at caps 1 / 64 on random prompts and 2.08× / 1.22× on MT-Bench. A public EAGLE-3 head emits 1.8–2.2 tokens per round on random prompts against 3.1–3.7 for the 0.6B draft, but 2.6–2.8 against 2.9–3.1 on MT-Bench, where it is the faster of the two at every cap (1.97× → 1.29× over sglang's default, against 1.78× → 1.09×). With tree verification it goes further (`results/l40s/m6_6_eagle3.csv`): the best shape gives 2.59× / 2.03× / 1.65× over sglang's default at caps 1 / 8 / 32, 1.24–1.45× the two-model path — on conversational text, tree-verified EAGLE-3 is the stronger algorithm. The largest tree (32 tokens verified per request per round) is nearly free at one request and falls to 1.05× at cap 32, where the card reaches its power limit; a second public head (AngelSlim) accepts 23–26% fewer tokens per round.

**Overlap across four platforms**, one offline harness, pinned pool (`results/*/m5_7_overlap.csv`; H800 `results/h800/m9_3_overlap_engine.csv`):

| 0.6B, batch cap | 8 | 32 | 128 |
|---|---|---|---|
| RTX 4060 Laptop (Ryzen 9 7945HX) | +0.9% | +1.5% | — |
| L40S (Xeon 6740E) | +5.4% | +5.2% | +6.8% |
| H100 (Xeon Platinum 8470) | +3.2% | +5.2% | +10.9% |
| H800 PCIe (Xeon Platinum 8458P) | +4.7% | +7.7% | +14.9% |

The gain is roughly host time hidden per step ÷ step time, set by the CPU and the GPU respectively; the cluster nodes pair them differently, which is why the H100 is lower than the L40S at small batches and higher at large ones.

Ported to a cluster L40S with the same container image (byte-identical, built locally and copied over): 32 requests of 1088 tokens with 256 output tokens each run at 2569 output tok/s through the engine and 2832 tok/s through 32 concurrent HTTP streams, against 744 / 738 tok/s on the 4060. Greedy output was checked on each device against that device's reference path; across devices the reference path itself differs at BF16 near-ties (see `docs/design.md`).

CUDA Graph memory: 7 graphs (batch sizes 1, 2, 4, …, 64) share one memory pool of about 0.1 GB (107,355,648 bytes in `m3_1_cuda_graph` runs, captured in 0.45 s), plus one 1.75 MiB KV block for padding rows; the KV pool is sized before capture and the graphs use the memory it leaves free.

Why the numbers look the way they do (shared blocks served from L2 in decode — measured with counters on the development GPU, inferred from timing on the H800; larger chunks worsening the ITL tail; kernel submission time that a decode graph removes; why overlap adds little once decode steps are graphs on the earlier platforms and much on the H800) is in the optimization log.

## Development environment

Everything runs inside one Docker image (`Dockerfile`), which is also the image converted to a SIF for cluster runs. Dependency versions are pinned exactly in `pyproject.toml` / `uv.lock` (torch 2.9.1+cu128, triton 3.5.1, flashinfer-python 0.6.7.post3, transformers 5.3.0, Python 3.12), matching the reference sglang 0.5.10 environment used for comparisons.

```bash
make image       # build the development image
make env-check   # toolchain, pinned versions, GPU, Triton/FlashInfer JIT, cache locations
make weights     # download the pinned Qwen3-0.6B snapshot
make test        # pytest
make bench-offline BENCH_ARGS="--workload shared --ablate radix --out NAME"   # engine-level benchmark
make bench          # primary benchmark: genai-bench over HTTP, with fairness checklist and sidecar
make bench-roofline # the device's measured copy / read bandwidth and BF16 GEMM rate, the denominators
make gate           # pre-merge regression check: the baseline commit and the working commit alternated in one session
```

Engine-level benchmarks (`bench/offline.py`) feed requests straight into the engine on an open-loop arrival schedule, alternate the compared settings in one process (A B B A ...), and write one CSV row per run to `results/<device>/` together with a sidecar JSON of the measurement conditions (GPU clocks, power limit and throttle reasons, temperature, versions, commit). A run refuses to start if the GPU is busy, the power configuration is wrong, or the working tree has uncommitted changes.

Requirements on the host: an NVIDIA driver supporting CUDA 12.8 or newer and Docker with the NVIDIA container runtime. JIT and model caches live in the `miniserve-cache` Docker volume, mounted at `/cache`.

Two build settings are fixed on purpose:

- **Compiler baselines**: C/C++ code is built with `-march=x86-64-v2` and CUDA code for `sm_89` only. `-march=native` on a development CPU with AVX-512 produces binaries that fault with illegal instructions on AVX2-only cluster nodes.
- **Cache locations**: FlashInfer (`FLASHINFER_WORKSPACE_BASE`), Triton (`TRITON_CACHE_DIR`), tvm-ffi (`TVM_FFI_CACHE_DIR`) and Hugging Face (`HF_HOME`) caches are redirected out of `$HOME`, which is small on shared clusters. `make env-check` fails if any of them resolves under `$HOME`.

## Correctness

`tests/test_consistency.py` is the correctness anchor: greedy decoding must match Hugging Face transformers token for token (same checkpoint, BF16, same seed). The model in `miniserve/model/qwen3.py` is a plain-PyTorch reference path that mirrors the transformers op order and precision, so its prefill logits are required to be bitwise equal to HF, which is stricter than token equality: a wrong norm weight in one layer can leave 64 greedy tokens unchanged while shifting logits by ~1.9. Optimized paths are checked against the same tests: batched, paged, cached, chunked, graph-replayed and overlapped decoding may diverge from the reference only where its top two logits are within a stated tolerance, and every token they emit is re-checked teacher-forced (details in `docs/design.md`). The whole suite runs against both block backends, and speculative decoding is held to the target model's own greedy output under the same rule.

Historical measurement source identifiers resolve through [the source revision map](docs/source-revisions.md). Original measurement records retain their recorded timestamps and revisions.
