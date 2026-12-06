# A deep-research agent on a prefix cache and a draft model

What happens to an inference engine's two standard tricks — keeping each conversation's KV cache in a prefix tree between requests, and two-model speculative decoding — when the client is a research agent rather than a chat user? An agent's calls form one growing context, separated by tool calls that last seconds and bring back thousands of tokens of retrieved text, and much of what the agent writes is copied from that text. This note measures both tricks on recorded agent traffic, on one GPU. Every number links to a row under `results/h800/` or a report under `profiling/h800/`; the figures are drawn from those rows by `bench/m8_figures.py`, and the per-cell readings by `bench/m8_readout.py`.

## Setup

- **Agent and model.** DR-Tulu-8B driving its own agent library's auto-search loop (web search, paper search, page reading by a reader model), close to the paper's evaluation configuration. Three differences: literature search is routed to Semantic Scholar, as the paper's text describes (the released evaluation command does not say); Semantic Scholar is rate-limited to one request per second, and the queueing lands in the gaps between calls; and two small patches to the agent library — page metadata that the reader service returns as a list is joined into the declared string before validation (otherwise the whole page is replaced by a validation error), and the rate limit itself.
- **Recording.** The agent ran against this engine's OpenAI-compatible server on an H800 PCIe: 102 trajectories, 537 model calls, with the time spent outside the engine after each call. The mean prompt is 4,618 tokens.
- **Replay.** `bench/trace_replay.py` replays the trace offline: a fixed number of trajectories in flight, each call submitted the recorded gap after the previous one finished (gaps scaled ×0, ×1 or ×4), greedy output of the recorded length. The next prompt is the trace's, not the engine's own output, so a cache can serve at most what the two outputs share. That bound is computed exactly per call (0.046 of the served share) and accounts for the difference between the live recording and its replay at the same pressure (0.794 against 0.745 served, 0.048).
- **Pressure.** ρ = trajectories in flight × mean prompt / KV pool tokens. Agent cells run 40 trajectories, 16 in flight unless stated, three rounds; pools of 40k, 80k and 160k tokens set ρ. A chat control replays UltraChat conversations, 119 in flight, which puts the same prompt volume in the pool as 16 agents.
- **Device.** One H800 PCIe (80 GB). The pool sizes are chosen, not forced by memory, so results are reported against ρ and against the gap's turnover rather than seconds or concurrency; where the knee falls in concurrency depends on the GPU's memory.

## 1. The cache keeps an agent's context only while the contexts in flight fit

![Prefix reuse against pressure and against the gap's turnover](../results/h800/figures/m8_pressure.png)

*Survival* is the share of the cache the previous call left that the next call still finds. Up to ρ = 0.58 it is 0.998–1.000 (the live recording itself: 0.995). At ρ = 0.92 it is 0.874; at ρ = 1.85, 0.607 (16 agents) and 0.537 (64 agents at ρ = 1.94). Under pressure a context is not lost whole: in the 40k pool, 70.5% of calls keep between 0.1 and 0.9 of it. This fits least-recently-used eviction of tree leaves, which trims a long context from its newest blocks backwards rather than dropping it; the eviction order itself was not logged.

Chat at the same pressure loses almost everything (0.025 against 0.607). Per gap, the 119 conversations write as much into the pool as the 16 agents do (turnover 0.516 against 0.514), but a chat context is a few hundred tokens (median reusable prefix 384), likely one or two tree nodes, so a single eviction takes all of it.

The gap matters through two channels that pull in opposite directions. Longer gaps let more foreign tokens through the pool (×4: survival falls with turnover as at ×1, the two curves within 0.093 per bin). But with no gap at all, survival is lower still (0.791): every trajectory is active at once, calls queue for admission, and a queued call's context is unpinned. Calls admitted within 50 ms keep everything (1.000, 267 calls); calls that waited 0.5 s or more keep 0.49 (192 calls). Turnover measures the gap only, not the queue, so the ×0 cell has no place on the turnover axis.

## 2. Time to first token: the tool output with the cache, the whole context without it

![Time to first token by call index; prefill computed per call](../results/h800/figures/m8_ttft.png)

With a large pool and the cache on, a call's first token waits for the prefill of what the tool brought back: about 100 ms (97–112 ms median at calls 1–8), flat in the call index. Without the cache it waits for the whole context and grows with it, from 215 ms at the second call to 812 ms at the ninth. Over the cells with the cache on, preemption causes at most 9.96% of all recomputed prefill; it is 25.5% for chat under pressure and 13.1% with the cache off under pressure.

Under pressure the median hides the cost. In the 40k pool the median time to first token is 306 ms, the 95th percentile 62.5 s, and time spent waiting for admission is 97% of all time to first token. At about the same ρ with four times as many agents in flight, the median is 2.59 s. Pressure decides how much of a context survives; the number of requests in flight decides how long they queue. During that queueing the GPU is not idle: in a 60 s timeline of the 40k-pool cell it is busy 99.4% of the time, 99.6% in steps where requests are waiting and 99.3% in steps where none are (`profiling/h800/m8_8_a1.nsys-rep`). The queue is pool capacity, not a stalled scheduler.

## 3. On an agent, a small draft is mostly a copying machine

![Draft acceptance by label](../results/h800/figures/m8_labels.png)

Qwen3-0.6B drafting for DR-Tulu-8B, γ = 4, each proposed position labelled by what the agent was writing there. Acceptance is 0.82 on spans copied verbatim from tool output and 0.67 on tool-call syntax, but 0.26–0.27 in reasoning and in the answer, which are 56% of the output. Overall it is 0.344, close to MT-Bench on the same pair (0.336): the total hides the split. Self-speculation (the target drafting for itself) reaches 0.97, about 0.96 in reasoning and answer, so the low rates are the draft's weakness rather than the target's unpredictability.

Acceptance falls from γ = 2 to γ = 4 (0.50 → 0.34) because a position can only be accepted if every earlier one in the round was; the per-position rate p (α = (p + … + p^γ) / γ) is the same in both arms: 0.62 on the agent's own text, within 0.013 per label; over all positions 0.665 and 0.663, which predict tokens per round (2.106 / 2.587 against 2.104 / 2.584 measured). p ranges from 0.92 on copied spans to 0.53 in reasoning, which is the case for choosing γ by what the agent is writing.

The time side: a round on the agent trace costs 56.3 ms against 37.5 ms on MT-Bench at the same batch (about 7.5). In timelines of both, the GEMM and elementwise time per round are the same within 0.06 ms; 99.7% of the difference is attention over the agent's longer context, and three quarters of it is in the draft, which reads that context once per proposed token (`profiling/h800/m8_8_s12n.nsys-rep`, `m8_8_s3n.nsys-rep`). On the agent trace γ = 2 outran γ = 4 (349 against 306 output tokens per second). Speculation was not compared with plain decoding on this workload.

## 4. Inside a decode step

In a node-level timeline of the 40k-pool cell (batch 4), a step's kernels take 14.3 ms: GEMMs 8.7 ms — about 94% of the copy bandwidth, counting the weights a GEMM streams (the embedding is gathered by row, not streamed) — attention 1.75 ms, and about 1,850 small elementwise and reduction kernels 3.84 ms, 27% of the step (`profiling/h800/m8_8_a1n.nsys-rep`). These runs use the reference operators (RMSNorm, rotary embedding, SiLU-and-multiply and residual adds as separate PyTorch primitives); the fused path was off. On the L40S, Qwen3-8B (the same architecture) runs the same kernels per step in 2.89 ms, 10.5% of a batch-8 step (`profiling/l40s/m6_4_ours_8B_decode8_nodes.nsys-rep`): they did not get faster on the faster GPU while the GEMMs did. The fused path's effect on this workload was not measured.

## Limits

- One model, one agent library. The scale of contexts and gaps is this agent's; ρ and turnover are meant to carry over, which is a claim, not a measurement.
- Replay is not online serving: no tools run, gaps are sleeps, outputs are greedy rather than sampled at the agent's temperature.
- One GPU model. The cells were measured on three H800 PCIe instances of one image, so comparisons across cells rest on shapes and ratios rather than small differences in time.
- The speculative path runs without the prefix cache and without overlap scheduling, so the two findings do not combine here.
- Timelines are read for shape only (the profiler inflates host time); magnitudes come from the runs without it. GPU counters were not readable on the host, so no kernel reached a measured DRAM throughput — only its duration.
- The draft is a base model that has not seen the agent's tool-call format; tool-call acceptance is high regardless.
