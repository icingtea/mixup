# mixup — Distributed MoE Inference with Offloading & Fault Tolerance

**B.Tech Project Presentation** · 12 minutes · 16 slides

> Slide format: `## N · Section — Title`. Speaker notes & timing live in `> Note:` blockquotes.

---

## 1 · Introduction

**mixup**: a framework that serves a single, **unmodified** Mixture-of-Experts (MoE) model
across a **heterogeneous cluster of GPUs and CPUs**, tolerating node failures without
restarting the workload.

Three pillars:

1. **Placement planner** — assigns experts to devices under hard memory budgets
2. **Tiered expert store** — offloads experts GPU → CPU → disk, reloading on demand
3. **Gossip-based fault recovery** — detects death, re-elects, resumes from a committed KV watermark

| | |
|---|---|
| **Students** | Jia Khot (2310110491) · Lalit Maurya (2310110164) |
| **Supervisor** | Dr. Archit Somani |
| **University** | Shiv Nadar University, Delhi NCR |

> Note (⏱ 0:30) — One-sentence hook: "We make big sparse models run on cheap, mixed hardware,
> and survive crashes mid-generation."

---

## 2 · Problem Statement & Motivation

**The problem.** MoE models decouple quality from compute by activating only a top-*k* subset
of experts per token — but the **full expert set must still be resident** at inference time.

- The model footprint is dominated by experts and **exceeds any single accelerator**.
  *(Granite 3B-A800M ≈ 6.6 GB; Qwen1.5-MoE-A2.7B ≈ 27 GB in fp16.)*
- Real clusters are **heterogeneous** (a few GPUs, many CPUs) and **fail**: any node,
  including the coordinator, can die mid-generation.

**Three concerns** this raises, addressed end-to-end:

1. **Place** experts across devices under per-device memory budgets
2. **Offload** experts between fast and slow storage as memory pressure fluctuates
3. Keep experts **available** when a node fails

**Significance.** Serving increasingly large models on affordable, mixed hardware, and making
long-running generation robust to failure — without retraining, distillation, or modifying the model.

> Note (⏱ 1:00) — Emphasise: capacity (fit a 27 GB model in ~8 GB fast memory) *and* availability.

---

## 3 · Literature Review — Parallelism & Offloading

**Expert parallelism** (shard experts across accelerators):
- **DeepSpeed-MoE** (Rajbhandari '22) — expert sharding + all-to-all; prunes/distils to trade quality for memory.
- **Tutel** (Hwang '23), **FasterMoE** (He '22) — adaptive parallelism, lighter dispatch.

**Offloading & caching** (treat expert weights as cacheable):
- **MoE-Infinity** (Xue '24) — experts in host/SSD memory, fetched on demand; activation-trace prefetch.
- **CoMoE** (Li '25) — closest prior work: storage ladder (GPU workspace → cache → CPU memory),
  adaptive offload-priority + eviction score, MLP prefetch predictor; **also aggregates/merges experts**.

> **Common assumption:** homogeneous, memory-rich accelerators whose aggregate memory holds
> every expert. This breaks on small, memory-limited, mixed GPU/CPU devices.

> Note (⏱ 0:45) — CoMoE is the direct ancestor of our offloading component.

---

## 4 · Literature Review — Fault Tolerance

**Membership & consensus:**
- **SWIM** (Das '02) — scalable failure detection: a node is *suspect* only after a direct
  ping **and** an indirect probe through a third node both time out; *dead* after a further grace period.
- **Raft** (Ongaro '14) — replicated ordered log, leader election, log matching
  (full machinery is heavier than a serving workload needs).

**What we take:** SWIM-style detection + a monotonic-epoch election decide *who* leads;
a lightweight commit quorum decides *when* a token is safe to emit — no full Raft state machine.

> Note (⏱ 0:45) — The indirect probe distinguishes a *dead* node from a *slow/partitioned* one
> without quadratic fan-out.

---

## 5 · Research Gaps & Novelty

**Gap:** parallelism assumes enough memory · offloading assumes one device or fixed placement ·
fault protocols ignore placement/memory. No prior system combines all three.

| Capability | Expert parallelism | CoMoE / MoE-Infinity | SWIM / Raft | **mixup** |
|---|---|---|---|---|
| Distribution | ✅ | ❌ single device | — | ✅ heterogeneous |
| Memory pressure | ❌ | ✅ | — | ✅ tiered offload |
| Fault tolerance | ❌ | ❌ | ✅ detect/consensus | ✅ recovery |

**Novel contributions:**

1. **Budget-constrained, latency-aware placement** across heterogeneous GPUs + CPUs.
2. **Multi-tier offloading** extended to disk and CPU-only devices (CoMoE ends at CPU memory).
3. **Fault tolerance** (detection → re-election → commit-before-emit) tied to placement & memory.

> Note (⏱ 0:45) — "First system to combine the three, for a single unmodified model."

---

## 6 · Methodology — System Architecture

```
        ┌──────────────────────────┐        HTTP: hidden state + top-k indices/weights
token → │  CENTRAL / LEADER node   │ ─────────────────────────────────────────────────┐
        │  embeddings · attention  │                                                  │
        │  norms · routers · head  │       ┌───────────┐  ┌───────────┐  ┌───────────┐
        │  generation loop (AR)    │ ─────▶│ expert    │  │ expert    │  │ expert    │
        └──────────────────────────┘       │  node 1   │  │  node 2   │  │  node 3   │
              ▲ partial sums reduce        └───────────┘  └───────────┘  └───────────┘
```

- **Leader** runs the dense layers (attention, router, norms); **expert nodes** hold disjoint
  expert blocks for every layer, served over HTTP.
- Layers run sequentially; only expert computation is distributed (it dominates params & FLOPs).
- A replicated **routing table** maps each expert to an (owner, slot, backup) triple under a monotonic epoch.
- Each device keeps the full model file on disk as the slowest storage tier.

> Note (⏱ 0:50) — Point at the diagram; emphasise two roles + the routing table.

---

## 7 · Methodology — Placement & Offloading

**Placement** (assign experts → nodes):
- Cost model: `t_comp(d,n) = f_d + n·p_d`; layer latency = worst node.
- Objective: `minₛ P₉₅(S) + β·C(S)/T + μ·V(S)` (latency + amortised churn + memory violation).
- **Search:** seed greedily by activation frequency → hill-climb on (expert, node) moves;
  budget is a **hard** constraint. Deterministic, replanned as statistics accumulate.

**Offloading** (tiered store, GPU → CPU → disk):
- Disk is a *capacity-only* tier — experts are loaded into the execution tier before running.
- **Eviction** score weighs predicted inactivity vs. recency & importance.
- **Prefetch** predicts next-layer experts and piggybacks activation probabilities;
  logistic-regression predictor (top-3 accuracy 0.78). Lazy, on-demand loading.

> Note (⏱ 0:50) — Placement = "what goes where"; offloading = "what stays in fast memory".

---

## 8 · Methodology — Fault Tolerance

1. **Detect** — SWIM-style gossip: *suspect* → indirect probe → *dead* after grace period.
2. **Elect** — monotonic epoch, GPU-first; the leader keeps its own experts (leader-as-owner).
3. **Reassign** — promote each dead expert's backup on another node; re-admit restarted nodes.
4. **Commit-before-emit** — replicate each token's KV to a quorum (`q = ⌊N/2⌋ + 1`) *before* emitting;
   on failover, resume from the last committed watermark.

**Guarantee:** at most the in-flight token is regenerated — no committed text is lost or duplicated.

> Note (⏱ 0:50) — The key result: failover is *detection-bound* (timeouts), not data-bound.

---

## 9 · Dataset & Evaluation Setup

**"Dataset" = model checkpoints + generation workloads** (this is an inference/serving study —
no training corpus).

| Model | Total | Active | Experts | Top-k | Layers | fp16 |
|---|---|---|---|---|---|---|
| Granite 1B-A400M | 1.3 B | 400 M | 32 | 8 | 24 | 2.6 GB |
| Granite 3B-A800M | 3.3 B | 800 M | 40 | 8 | 32 | 6.6 GB |
| Qwen1.5-MoE-A2.7B | 14.3 B | 2.7 B | 60 | 4 | 24 | 27 GB |

**Cluster (5 nodes, one host):** 2 × RTX 5060 GPU (4 GB VRAM each) + 3 × CPU (4 cores, 5 GB RAM).

**Workloads:** autoregressive generation at 32 / 128 / 512 tokens; fault injection
(leader kill, expert kill, kill-all, rejoin); a per-GPU budget sweep. Metrics: throughput (tok/s),
per-expert round-trip (compute/network/serialise), residency %, recovery time.

> Note (⏱ 0:45) — Qwen (27 GB) is several × the cluster's fast memory → stress-test for offloading + recovery.

---

## 10 · Results — Generation Throughput

Tokens/second (median):

| Scenario | 1B-A400M | 3B-A800M | Qwen 14.3B |
|---|---|---|---|
| small (32 tok) | 2.42 | 0.83 | 0.35 |
| medium (128 tok) | 2.80 | 1.06 | 0.32 |
| large (512 tok) | 2.68 | 1.25 | 0.26 |

- 1B → 3B: ~2× per-expert compute → roughly half the throughput.
- 3B → Qwen: another **~10× drop** — experts overflow fast memory (residency 7–29%), so every token pays disk reloads.

**Vs. existing approaches:** the drop at 14.3 B mirrors MoE-Infinity's finding that eager serving
degrades sharply once experts no longer fit fast memory (they report 3–16× from caching).
*(Direct head-to-head vs. vLLM/CoMoE is future work; this study quantifies the offloading cost in isolation.)*

> Note (⏱ 0:45) — One takeaway: throughput is governed by *residency*, not just compute.

---

## 11 · Results — Per-Expert Round-trip

Mean per-expert round-trip (ms):

| Model | Compute | Network | Serialise | Total |
|---|---|---|---|---|
| 1B-A400M | 3.65 | 3.25 | 0.99 | 6.91 |
| 3B-A800M | 6.78 | 4.10 | 1.81 | 10.88 |
| Qwen 14.3B | **64.51** | 5.19 | 1.99 | **69.70** |

- 1B **communication-bound** (network 40%) → 3B **compute-bound** (52%) → Qwen **92% compute**.
- Scaling grows expert compute (3.7 → 6.8 → 64.5 ms) far faster than network
  (3.3 → 4.1 → 5.2 ms): a request carries one token's hidden state regardless of model size.
- Serialisation is a small but fixed cost → an obvious optimisation target (raw binary transport).

> Note (⏱ 0:40) — "The offloading tax shows up as compute time, not network."

---

## 12 · Results — Fault Injection

Median recovery time (s), 15 runs each:

| Scenario | 1B (32 exp) | 3B (40 exp) | Qwen (60 exp) |
|---|---|---|---|
| leader fail-over | 11.17 | 11.19 | 10.69 |
| expert death (GPU) | 1.88 | 1.90 | 4.27 |
| expert death (CPU) | 1.80 | 7.29 | 1.58 |
| node rejoin | 15.48 | 16.11 | 24.29 |
| kill all experts | 7.53 | 16.20 | 15.19 |

- **Leader fail-over is flat (~11 s) regardless of model size** — dominated by detection timeouts + dense-model reload.
- Expert death roughly doubles at 14.3 B (a 396 MB expert is slower to reassign).
- In-flight requests at a leader kill are retried; commit-before-emit limits regeneration to one token.

> Note (⏱ 0:50) — Highlight the flat leader line → "detection-bound, not data-bound".

---

## 13 · Results — The Offloading Cliff

Per-GPU budget sweep (3B model, 128 tokens, 10 runs each):

| GPU budget | Throughput (tok/s) | GPU resident % | Server (ms) |
|---|---|---|---|
| 300 MB | 1.10 | 18 | 7.22 |
| 600 MB | 1.04 | 31 | 8.28 |
| 900 MB | 0.97 | 42 | 8.23 |
| **1200 MB** | **1.57** | **84** | **4.06** |
| 1500 MB | 1.71 | 96 | 3.55 |

- A **crisp cliff at ≈1.2 GB** (the eight experts a GPU is expected to hold).
- Below it: occupancy < 50%, per-expert compute >2×, throughput −40%.
- **Qwen sits permanently below this cliff** at any budget → the offloading regime made permanent.

> Note (⏱ 0:45) — "The cliff is the correct operating point for capacity planning."

---

## 14 · Results — Scaling & Cold Start

**Warm-up** — per-expert server time, cold (first 8 tokens) → steady (token 128+):

| Model | Cold | Steady |
|---|---|---|
| 1B-A400M | 22.4 ms | 3.5 ms |
| 3B-A800M | 23.9 ms | 6.6 ms |
| Qwen 14.3B | **155.9 ms** | **62.7 ms** |

- First tokens are ~an order of magnitude slower while the cache warms from disk.
- Qwen's curve stays high — its cache never covers the 27 GB model.

**Other findings:**
- **Tail latency:** median 2–5 ms, p99 40–93 ms (20–40× tail) — memory pressure injects occasional stalls.
- **Load distribution:** 1B → GPUs serve 63% of requests; 3B → only 45% (budgets force load onto CPUs).

> Note (⏱ 0:45) — Tie back: prefetch (Slide 7) is what hides the cold-start stall.

---

## 15 · Conclusion & Future Directions

**Findings.**
- Placement converges to a budget-constrained, latency-aware assignment; hot experts land on fast devices.
- Fault recovery is **detection-bound and model-independent** until the model outgrows fast memory
  (leader ~11 s at all scales; expert death → ~4 s, rejoin → ~24 s at 14.3 B).
- Offloading shows a **crisp cliff (~1.2 GB/GPU)**; below it throughput falls ~40% and compute >2×.
- Net: a 27 GB model served on a 4+4 GB GPU / 15 GB CPU pool, quantifying feasibility and the
  **cost of memory pressure** for capacity planning.

**Future work.**
- **Expert aggregation** (CoMoE's other half) to serve even larger models.
- **Substitution error-correction** — serve a similar resident expert on a prefetch miss.
- **Compiled hot path** (Rust/Go) + raw TCP/gRPC data plane to cut serialisation overhead.
- **Real distributed cluster** evaluation over a low-latency LAN.

> Note (⏱ 0:45) — End on the "one number" story: 11 s failover, ~1.2 GB cliff, 27 GB model.

---

## 16 · References

[1] N. Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer," *ICLR*, 2017.
[2] D. Lepikhin et al., "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding," *ICLR*, 2021.
[3] W. Fedus, B. Zoph, N. Shazeer, "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity," *JMLR*, 2022.
[4] A. Q. Jiang et al., "Mixtral of Experts," *arXiv:2401.04088*, 2024.
[5] IBM Research, "Granite 3.1 Language Models," Hugging Face, 2024.
[6] S. Rajbhandari et al., "DeepSpeed-MoE: Advancing MoE Inference and Training…," *ICML*, 2022.
[7] C. Hwang et al., "Tutel: Adaptive Mixture-of-Experts at Scale," *MLSys*, 2023.
[8] J. He et al., "FasterMoE: Modeling and Optimizing Training of Large-Scale Dynamic Pre-Trained Models," *PPoPP*, 2022.
[9] L. Xue et al., "MoE-Infinity: Efficient MoE Inference on Personal Machines…," *arXiv:2401.14361*, 2024.
[10] M. Li et al., "CoMoE: Collaborative Optimization of Expert Aggregation and Offloading…," *arXiv:2508.09208*, 2025.
[11] A. Das, I. Gupta, A. Motivala, "SWIM: Scalable Weakly-consistent Infection-style Process Group Membership Protocol," *DSN*, 2002.
[12] D. Ongaro, J. Ousterhout, "In Search of an Understandable Consensus Algorithm," *USENIX ATC*, 2014.

---

## Timing budget (12 min)

| Slides | Section | Time |
|---|---|---|
| 1 | Introduction | 0:30 |
| 2 | Problem & motivation | 1:00 |
| 3–4 | Literature review | 1:30 |
| 5 | Gaps & novelty | 0:45 |
| 6–8 | Methodology | 2:30 |
| 9–14 | Dataset, results, evaluation | 4:40 |
| 15 | Conclusion & future | 0:45 |
| 16 | References | (hold) |
| | **Total** | **≈ 11:40 + buffer** |
