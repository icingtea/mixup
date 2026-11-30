// ---- Metadata (edit here) ----
#let project-title = "mixup: A Framework for Distributed Mixture-of-Experts Inference with Expert Offloading and Fault Tolerance"
#let university = "Shiv Nadar University, Delhi NCR"
#let institution = "Shiv Nadar IOE"
#let department = "Department of Computer Science and Engineering"
#let school = "School of Engineering"
#let degree = "Bachelor of Technology"
#let field = "Computer Science and Engineering"
#let month-year = "November, 2026"
#let supervisor-name = "Dr. Archit Somani"
#let supervisor-designation = "Assistant Professor"

// A centred, bold front-matter heading (Certificate, Declaration, …).
#let front-heading(title) = align(
  center,
  block(above: 0pt, below: 1.4em, text(weight: "bold", size: 14pt)[#title]),
)

// An underlined blank line for names / signatures.
#let sig-line = box(width: 8cm, height: 0.5em, stroke: (bottom: 0.4pt))

// ---- Base page / text setup ----
#set page(
  paper: "a4",
  margin: (top: 2.5cm, bottom: 2.5cm, left: 2.5cm, right: 2.5cm),
  number-align: center + bottom,
)
#set text(font: "New Computer Modern", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: none)

// Level-1 headings (front-matter sections and chapter titles) are centred and bold,
// matching the sample's chapter-title style.
#show heading.where(level: 1): it => block(
  above: 1.8em,
  below: 1.2em,
  align(center, text(weight: "bold", size: 14pt)[#it.body]),
)

// ============================ FRONT MATTER ============================
// Title page, certificate, declaration and acknowledgement are unnumbered.

#set page(numbering: none)

// ---- (i) Title page ----
#align(center)[
  #v(0.6cm)
  #text(weight: "bold", size: 16pt)[#project-title]

  #v(1.1cm)
  Project Report Submitted in Partial Fulfilment of the\
  Requirements for the Degree of

  #v(0.5cm)
  #strong[#degree]\
  #emph[in]\
  #strong[#field]

  #v(0.7cm)
  Submitted by

  Jia Khot (Roll No. 2310110491)\
  Lalit Maurya (Roll No. 2310110164)

  #v(0.7cm)
  Under the Supervision of

  #supervisor-name\
  #supervisor-designation

  #v(0.9cm)
  #image("snu.svg", width: 6cm)
  #v(0.3cm)
  #university

  #school

  #department

  #v(0.9cm)
  #month-year
]

#pagebreak()

// ---- Certificate ----
#image("snu.svg", width: 5cm)
#v(0.6cm)
#front-heading[Certificate]
#v(0.4cm)

This is to certify that the project titled “#project-title” is submitted by Jia Khot
(Roll No. 2310110491) and Lalit Maurya (Roll No. 2310110164), #field, #institution in the
partial fulfilment of the requirements for the award of the degree of #degree in #field. This work was completed under the supervision of
#supervisor-name. No part of this dissertation/report has been submitted elsewhere for
award of any other degree.

#v(2.0cm)

#align(right)[
  #supervisor-name\
  #supervisor-designation\
  #school\
  #department
]

#v(2.5cm)

Signature with date: #sig-line

#pagebreak()

// ---- (ii) Declaration ----
#front-heading[Declaration]

I/We declare that this written submission represents my ideas in my own words and where
others’ ideas or words have been included, I have adequately cited and referenced the
original sources. I also declare that I have adhered to all principles of academic honesty
and integrity and have not misrepresented or fabricated or falsified any idea/data/fact/
source in my submission. I understand that any violation of the above will be cause for
disciplinary action by the University and can also evoke penal action from the sources
which have thus not been properly cited or from whom proper permission has not been taken
when needed.

#v(2.0cm)

Name of the Student: #sig-line

#v(1.2cm)

Signature and Date: #sig-line

#v(0.4em)
(for all members of the group)

// Transition to numbered front matter (roman numerals), Contents = i.
#counter(page).update(0)
#set page(numbering: "i")
#pagebreak()

// ---- (iii) Acknowledgement ----
#front-heading[Acknowledgement]

I would like to express my deepest gratitude to #supervisor-name for the continuous
support, expert guidance, and encouragement throughout this project. The insightful
feedback received has been instrumental in shaping the direction of this work.

I am also thankful to the #department at #institution for providing the necessary
resources and an encouraging environment to carry out this project.

A special thanks to my family and friends for their endless support, patience, and
understanding, which has been a source of strength throughout.

#v(2.0cm)

Regards,\
Jia Khot (Roll No. 2310110491)\
Lalit Maurya (Roll No. 2310110164)

#pagebreak()

// ---- (iv) Table of Contents ----
#front-heading[Contents]
#outline(title: none, indent: 1.5em)

#pagebreak()

// ---- (v) List of Tables ----
= List of Tables
#outline(title: none, target: figure.where(kind: table))

#pagebreak()

// ---- (vi) List of Figures ----
= List of Figures
#outline(title: none, target: figure.where(kind: image))

#pagebreak()

// ---- (vii) Abstract ----
= Abstract

Mixture-of-Experts (MoE) models achieve state-of-the-art quality at a fraction of the
per-token compute cost by activating only a small subset of experts for each input.
However, even a sparse MoE model is too large to fit in the memory of a single accelerator,
which makes deployment on a single device impractical. This project presents *mixup*, a
framework for distributed MoE inference that shards expert weights across a heterogeneous
cluster of GPUs and CPUs, transparently routes each token to the active experts, and
tolerates node failures without restarting the workload.

The framework is built around three contributions. First, a *placement planner* assigns
experts to nodes subject to per-device memory budgets, so that a model larger than any one
device can be served collectively. Second, a *tiered expert store* offloads experts from
fast memory to slower storage when a device exceeds its budget and reloads them on demand,
enabling a smooth cost–capacity trade-off. Third, a *gossip-based failure recovery*
mechanism detects node death, reassigns the dead node’s experts, elects a new leader, and
re-admits restarted nodes.

The system is evaluated across three model scales (1.3 B total with 400 M active, 3.3 B total with 800 M
active, and 14.3 B total with 2.7 B active) on a five-node cluster of two GPUs and three
CPUs, emulated on a single machine. Fault-injection experiments show that leader fail-over
completes in ≈11 s independent
of model size, while expert reassignment and node re-admission grow with the model: expert
death is repaired in ≈2 s at the smaller scales but ≈4 s at 14.3 B, and node rejoin rises
from ≈16 s to ≈24 s. A budget sweep reveals a sharp off-loading cliff: below ≈1.2 GB of
resident expert budget per GPU, expert latency grows ≈3× and throughput drops by up to 40%,
quantifying the cost of off-loading and guiding capacity planning.

// Transition to main body (arabic numerals), Chapter 1 = 1.
#counter(page).update(0)
#set page(numbering: "1")
#pagebreak()

// ============================ MAIN BODY ============================

= Chapter 1: Introduction

Large language models have become the foundation of modern natural language processing, but
their capabilities scale with the number of parameters, and so does the cost of serving
them. Mixture-of-Experts (MoE) models decouple the two: they split the feed-forward layers
of a transformer into many small *experts*, and a learned router activates only a small
top-$k$ subset for each input token @shazeer2017moe. An MoE model therefore offers the
representational capacity of a far larger dense model at a fraction of the per-token
compute, an idea scaled to trillion-parameter systems in GShard @lepikhin2021gshard and
Switch Transformers @fedus2022switch and adopted by open models such as Mixtral
@jiang2024mixtral and IBM Granite 3.1 @granite31.

The property that makes MoE models cheap to run is what makes them hard to deploy. Although
only $k$ experts are active per token, the *full* expert set must be available at inference
time, so the model footprint is dominated by its experts and can exceed any single device.
Granite 3.1 3B-A800M, for example, holds 3.3 B parameters (of which 800 M are active) and
occupies about 6.6 GB in half precision. Serving such a model across a *heterogeneous*
cluster of GPUs and CPUs raises three concerns: experts must be *placed* across devices
under per-device memory budgets, *offloaded* between fast and slow storage as memory
pressure fluctuates, and kept *available* when a node, including the coordinator, fails.

This report presents *mixup*, a framework that addresses all three concerns while leaving
the model and its router unchanged. A resource-aware placement planner assigns experts to
devices by optimising expected inference latency subject to hard memory budgets. A tiered
expert store manages each expert's residency across GPU, CPU, and disk tiers, evicting under
a byte budget and prefetching predicted next-layer experts. A gossip-based fault-recovery
layer detects node death, elects a new leader, promotes replica backups, and re-admits
restarted nodes with commit-before-emit logging.

The system is evaluated across three model scales (1.3 B total with 400 M active, 3.3 B total with 800 M
active, and 14.3 B total with 2.7 B active) on a five-node cluster of two GPUs and three
CPUs, emulated on a single machine. Leader fail-over completes in roughly 11 s independent
of model size, while expert
reassignment and node re-admission grow with the model, and a sweep of the per-GPU expert
budget reveals a sharp off-loading cliff below roughly 1.2 GB at which throughput drops by
up to 40%.

= Chapter 2: Related Work

== 2.1 Mixture-of-Experts Models

Mixture-of-Experts models scale a transformer's capacity without a proportional increase in
compute by splitting the feed-forward block into many experts and routing each token to only
a few. The sparsely-gated MoE layer of Shazeer *et al.* pairs each expert with a trainable
gating network that selects a small top-$k$ subset per token, so only a fraction of the
parameters are exercised for any input @shazeer2017moe. A subtlety this introduces is
*routing collapse*: the gate can learn to send every token to a handful of experts, wasting
the rest. The standard remedy, introduced alongside the sparsely-gated layer, is a pair of
auxiliary losses: an *importance* loss that penalises an unequal batchwise distribution of
gate weights, and a *load* loss that does the same for a smooth estimate of the fraction of
tokens routed to each expert. GShard scaled the approach to a 600-billion parameter model,
adding top-2 routing, a per-expert capacity limit, and sharding of experts across an entire
pod of accelerators @lepikhin2021gshard. Switch Transformers simplified routing to top-1 and
showed that a single expert per token is sufficient at scale, trading a little quality for a
large reduction in routing and communication cost @fedus2022switch.

@lit_moe illustrates the sparse-routing mechanism that all of these systems share.

#figure(
  align(center, [
    #set text(size: 11pt)
    #let nd(body) = box(inset: (x: 14pt, y: 6pt), radius: 4pt, stroke: rgb("#2e6da4") + 1pt, fill: rgb("#e8f1f8"), body)
    #let sel(body) = box(width: 34pt, inset: (y: 5pt), radius: 4pt, stroke: rgb("#2e6da4") + 1pt, fill: rgb("#2e6da4"), align(center, text(fill: white, body)))
    #let plain(body) = box(width: 34pt, inset: (y: 5pt), radius: 4pt, stroke: rgb("#b6b6b6") + 1pt, fill: rgb("#f2f3f5"), align(center, body))
    #nd([token $x$])
    #v(3pt)
    #text(size: 12pt)[↓]
    #v(3pt)
    #nd([router (top-$k$ gate)])
    #v(3pt)
    #text(size: 12pt)[↓]
    #v(3pt)
    #box(inset: 6pt, radius: 4pt, stroke: rgb("#b6b6b6") + 1pt, fill: rgb("#f7f8fa"))[
      #stack(dir: ltr, spacing: 4pt,
        plain([$E_0$]), plain([$E_1$]), sel([$E_2$]), plain([$E_3$]),
        plain([$E_4$]), plain([$E_5$]), sel([$E_6$]), plain([$E_7$]),
      )
    ]
    #v(3pt)
    #text(size: 12pt)[↓]
    #v(3pt)
    #box(inset: (x: 14pt, y: 6pt), radius: 4pt, stroke: rgb("#b9770e") + 1pt, fill: rgb("#fdebd0"), [$y = sum_i w_i E_i(x)$])
    #v(4pt)
    #text(size: 10pt, fill: rgb("#666666"))[only the $k$ shaded experts run per token; the other $E-k$ stay idle]
  ]),
  caption: [Sparse Mixture-of-Experts routing. A learned gate selects a small top-$k$ subset
    of experts per token; only those experts run and the rest stay idle.],
) <lit_moe>

Among open MoE language models, Mixtral popularised the 8-expert, top-2 decoder architecture
and demonstrated that a sparse model can match the quality of a much larger dense one at a
fraction of the active compute @jiang2024mixtral. The IBM Granite 3.1 family, the model
family used throughout this report, provides compact MoE decoders whose active parameter
count is a small fraction of the total: the 1B-A400M variant routes top-8 of 32 experts with
400 M active parameters, and the 3B-A800M variant routes top-8 of 40 experts with 800 M
active parameters @granite31. These two variants are the two scales evaluated in this report.

== 2.2 Expert Parallelism

Because the experts dominate an MoE model's parameters, the first systems to serve large MoE
models distributed them across many accelerators. DeepSpeed-MoE provides expert parallelism
for both training and inference, sharding experts across GPUs and exchanging activations with
an all-to-all communication primitive; it also prunes, distils, or reuses experts to
trade quality for memory @rajbhandari2022deepspeedmoe. Tutel and FasterMoE refine the
dispatch path for dynamic sparsity: Tutel introduces adaptive expert parallelism and an
optimised all-to-all, while FasterMoE uses shadow expert transmission and a lighter
communication schedule @hwang2023tutel @he2022fastermoe. These systems all assume a
homogeneous pool of accelerators whose aggregate memory can hold every expert, an assumption
that breaks on the small, memory-limited, and mixed GPU/CPU devices this report targets.

== 2.3 Expert Offloading and Caching

A complementary line of work treats expert weights as a cacheable resource rather than
something that must always be resident. MoE-Infinity keeps expert weights in host memory and
SSD and fetches them on demand, arguing that in single-user, batch-one inference the
activation pattern is sparse enough that a small expert cache suffices; it traces the
activation history of each request and uses the nearest matching trace to drive cache
replacement and prefetch, reporting 3–16× per-token latency improvements over eager systems
such as vLLM and DeepSpeed @xue2024moeinfinity.

CoMoE is the closest prior work and the direct ancestor of the offloading component in this
report @li2025comoe. It jointly optimises expert *aggregation* and *offloading* for
mobile-edge devices, driven by a time-varying model of each device's resources. Its resource
perception layer smooths noisy compute, memory, and bandwidth measurements with an
exponentially weighted moving average, derives a per-device stability and heterogeneity
score, and predicts performance with a polynomial regression refined online. On top of this,
CoMoE builds a storage ladder of GPU workspace, GPU cache, and CPU memory (offloading runs
over the PCIe link to CPU memory, never to disk) and applies an
offload-priority score that weighs an expert's activation frequency against its retrieval
cost; a two-layer MLP predicts the next layer's expert activations so a threshold-gated
prefetch can hide transfer latency; and an eviction score combining predicted inactivity,
recency, and importance decides what to drop. Its aggregation path goes further, merging
similar experts into principal experts and switching between precomputed model variants as
memory changes, reporting up to 70% memory reduction and 10.5% lower latency.

@lit_ladder shows CoMoE's hierarchy, and @mixup_ladder the disk-backed ladder
that mixup adds. CoMoE's offloading path ends at CPU memory, which caps how large a model it
can serve on a single device. mixup extends the ladder one tier lower with a disk-backed
capacity store, and adds a CPU-only device ladder of CPU memory and disk, so a cluster whose
aggregate memory still falls short can serve a model by paging experts from disk on demand.

#figure(
  image("lit_ladder.png", width: 85%),
  caption: [CoMoE's memory hierarchy: GPU workspace, GPU cache, and CPU memory. There is no
    disk tier; offloading runs over the PCIe link to CPU memory.],
) <lit_ladder>

#figure(
  image("mixup_ladder.png", width: 85%),
  caption: [The disk-backed ladder that mixup adds. A GPU-capable device gains a disk tier as
    a capacity-only store, and CPU-only devices use a CPU-memory to disk ladder. Disk is never
    an execution tier.],
) <mixup_ladder>

This report adopts CoMoE's offloading family (lazy on-demand loading, predictive prefetch,
and score-based eviction, adapted to CPU-only and disk-backed tiers) but deliberately
*excludes* its aggregation path: the model and router are never modified. What CoMoE does not
address, and what mixup adds, is budget-constrained *placement* across a heterogeneous pool
and *fault tolerance*.

== 2.4 Fault Tolerance and Membership

Serving from a cluster introduces a failure mode that single-device systems do not have: a
node, including the coordinator, can die mid-generation. Membership protocols provide the
detection primitive. SWIM achieves scalable, weakly-consistent failure detection through
randomised probing, where a node is marked *suspect* only after a direct ping and an indirect
probe through a third node both time out, and *dead* only after a further grace period
@das2002swim. The indirect probe distinguishes a genuinely failed node
from a merely slow or partitioned one without a quadratic probe fan-out. @lit_swim
shows the two-stage probe. Classical failure
detectors frame the same trade-off as completeness versus accuracy: a detector can either be
sure to eventually mark every failure, or sure not to mark a healthy node, but not both in an
asynchronous system. Consensus protocols such as Raft generalise membership into a
replicated, ordered log with leader election and log matching, but their full machinery is
heavier than a serving workload needs @ongaro2014raft. This report follows the same division:
SWIM-style detection and a monotonic epoch election decide *who* leads, and a lightweight
commit quorum decides *when* a generated token is safe to emit, without the full Raft state
machine.

#figure(
  image("lit_swim.png", width: 85%),
  caption: [SWIM-style failure detection. A node is declared suspect only after both a direct
    ping and an indirect probe through a third node time out, and dead only after a further
    grace period.],
) <lit_swim>

== 2.5 Summary and Positioning

To the best of our knowledge, mixup is the first system to combine budget-constrained,
latency-aware expert placement across heterogeneous GPUs and CPUs, multi-tier expert
offloading with predictive prefetch, and gossip-based fault tolerance with commit-before-emit,
for a single unmodified MoE model. Expert parallelism systems handle distribution but assume
homogeneous, memory-rich accelerators; offloading systems such as CoMoE and MoE-Infinity
handle memory pressure but assume a single device or a fixed placement; fault-tolerance
protocols provide detection and consensus but say nothing about expert placement or memory.
mixup integrates these three, and the evaluation in Chapter 8 shows how they interact under
fault injection and memory pressure.

= Chapter 3: Methodology

== 3.1 Design Goals and Approach

mixup serves a single, unmodified Mixture-of-Experts model across a heterogeneous cluster
of GPUs and CPUs. The design is governed by four principles. First, the model and its router
are never modified: placement, offloading, and fault tolerance are layered *around* the
model, so the generated text is bit-identical to an unsharded reference and no retraining,
distillation, or expert merging is required. Second, the system is decomposed into two roles
(a leader that runs the dense layers and expert nodes that serve expert computation),
coordinated through a single replicated routing table. Third, every resource decision is
made against an explicit, measurable budget (the bytes of expert weights a node may keep
resident), so the cost–capacity trade-off is quantifiable rather than implicit. Fourth,
correctness under failure is a first-class concern: the system commits generated tokens to a
quorum before emitting them, so a fail-over never loses or duplicates committed text.

== 3.2 System Model

A cluster is a set of $N$ nodes on one network. Each node carries a device profile (an
execution type of GPU or CPU, a compute rate, a disk bandwidth, and a per-tier byte budget)
and a role. The single leader holds the token embeddings, the attention blocks, the routers,
and the final norm; it is the only node that runs the dense part of the forward pass, and it
owns the autoregressive generation loop. The remaining nodes are expert nodes, each holding a
possibly non-contiguous subset of the experts for every layer. A routing table maps every
expert to an (owner, slot, backup) triple and is replicated to all nodes under a monotonic
epoch, so concurrent updates are totally ordered. All traffic (expert dispatch, KV
replication, and commit acknowledgements) shares one HTTP control plane.

== 3.3 KV-Cache Consensus and Commit-before-emit

Autoregressive generation is stateful: each emitted token's attention keys and values feed
every later token, so a leader that dies mid-generation would otherwise lose the attention
state and be forced to regenerate from scratch. mixup treats the KV cache as a replicated
ledger and commits tokens to a quorum before emitting them. @kvconsensus shows the
protocol. The leader generates a token and appends its attention KV to the local cache; it
then replicates the token's KV to the other nodes and waits for a majority to acknowledge;
only then is the token marked committed and emitted to the client. On a fail-over, the
promoted leader resumes generation from the last committed watermark, truncating the at most
one in-flight, uncommitted token. Because only committed tokens are emitted, a fail-over
regenerates at most the in-flight token, so no committed text is lost or repeated. The
mechanism is lighter than full consensus: SWIM and the epoch election decide
*who* leads, while the commit quorum decides only *when* a token is safe to emit.

#figure(
  image("kv_consensus.png", width: 80%),
  caption: [Commit-before-emit. The leader appends each token's KV to a replicated ledger and
    emits it only after a majority of nodes acknowledge, so a fail-over resumes from the last
    committed token without losing or duplicating output.],
) <kvconsensus>

== 3.4 Failure Recovery Pipeline

@failoverpipeline shows the end-to-end recovery path, which composes the mechanisms
detailed in later chapters. When a node stops answering pings, the gossip layer marks it
*suspect* and probes it indirectly through a third node; if both time out, the node is
declared *dead*. Its experts are then reassigned to the survivors; each expert's backup is
promoted first, and least-loaded re-placement applies only when the backup is also
unavailable. If the dead node was the leader, a surviving node claims the next epoch,
preferring GPUs, and loads the dense model. Generation then resumes from the last committed
KV watermark. A restarted node announces itself with a fresh incarnation, is re-admitted, and
receives a share of experts back.

#figure(
  image("failover_pipeline.png", width: 90%),
  caption: [The failure-recovery pipeline, from failure detection through expert reassignment
    and leader election to resuming generation from the last committed KV state.],
) <failoverpipeline>

== 3.5 The Heuristics in Form

This section states the scoring and decision rules the system applies, in the order the
chapters introduce them, together with the purpose of each. A rule reused across chapters is
stated once and referred back to. The offloading rules are adapted from CoMoE @li2025comoe.

*Resource perception.* A device's compute, memory, and bandwidth are noisy and time-varying,
so the planner never acts on a raw reading. It tracks an exponentially weighted moving
average of each indicator,

$ hat(r)(t) = alpha r(t) + (1 - alpha) hat(r)(t - 1) $ #h(1fr) (3.1)

whose *stability* (the complement of its coefficient of variation over a rolling window of
$w$ samples) says how aggressively the system may react:

$ S_r(t) = 1 - sigma_r(t) slash hat(r)(t) $ #h(1fr) (3.2)

A device's *heterogeneity* is its mean normalized difference from its peers, over the
weighted resource dimensions:

$ H_(d_i) = 1/(N - 1) sum_(j != i) D_(i j), quad D_(i j) = sum_r w_r (|r_(d_i) - r_(d_j)|) / (max(r_(d_i), r_(d_j))) $ #h(1fr) (3.3)

$H_(d_i)$ is used only as a conservative tie-breaker: at equal placement cost, the
less-outlier device wins. Equations 3.1–3.3 feed the placement cost model of Section 5.2.

*Placement.* Serving $n$ experts on a device costs a fixed term plus a per-expert term, and a
layer's dispatch cost is the worst over the nodes serving it:

$ t_"comp"(d, n) = f_d + n dot p_d, quad t_"layer" = max_d ( "RTT"_d + t_"comp"(d, n_d) ) $ #h(1fr) (3.4)

The placement objective, minimized over the assignment $S$ of experts to devices, is the
95th-percentile per-token latency plus an amortized churn term and a memory-violation
penalty:

$ min_S quad P_95(S) + beta C(S) slash T + mu V(S) $ #h(1fr) (3.5)

where $C(S)$ is the one-time reload cost of the moved experts, $T$ the horizon over which it
is amortized, and $V(S)$ the bytes by which any device exceeds its budget. The search that
minimizes Equation 3.5 is the subject of Section 5.3.

*Offloading.* When a device exceeds its byte budget, three rules decide what to keep, what to
evict, and what to prefetch. The *retention* score keeps experts that are both frequent and
expensive to reload:

$ P_"offload"(e) = gamma f_"act"(e) + (1 - gamma) min(1, L_"load"(e) slash L_"scale") $ #h(1fr) (3.6)

The *eviction* score evicts experts that are predicted inactive, stale, or unimportant:

$ S_"evict"(e) = (1 - delta)(1 - p(e)) + delta ( lambda slash f_"recent"(e) + (1 - lambda) slash I(e) ) $ #h(1fr) (3.7)

The *prefetch* threshold admits an expert into fast memory only when its predicted
probability clears a stability- and memory-scaled bar:

$ theta_"pre" = theta_"base" slash (S_b (1 + theta_"mem" f)) $ #h(1fr) (3.8)

where $f$ is the free fraction of the execution tier and $S_b$ the bandwidth stability.
Equations 3.6–3.8 are applied in Chapter 6.

*Fault tolerance.* A generated token is emitted only once a strict majority of the $N$ nodes
has acknowledged its KV entry,

$ q = floor(N slash 2) + 1 $ #h(1fr) (3.9)

which is the commit quorum of Section 7.4.

= Chapter 4: System Architecture

== 4.1 Overview and Roles

mixup partitions a Granite MoE model across a set of nodes on a shared network, keeping the
model and router unchanged. There are two roles. The *central* node, which is also the
cluster *leader*, holds everything except the experts: the token embeddings, the
self-attention blocks, the layer norms, the routers, and the final language-model head. The
*expert* nodes each hold a block of experts (a contiguous or non-contiguous set of expert
indices) for every layer, and serve them over HTTP. The leader may itself own experts,
which it computes locally without a network round-trip.

The layer sequence is *not* parallelised: layers execute one after another on the central,
and only the expert computation is distributed. This is because attention and the
routers are dense and small relative to the experts, which dominate the parameters and
FLOPs and are embarrassingly partitionable. @architecture shows the topology.

#figure(
  image("architecture.png", width: 100%),
  caption: [The two-role topology of mixup. The central node runs the dense layers and
    dispatches each token's top-$k$ experts; the expert nodes hold disjoint expert blocks
    for every layer and return partial sums.],
) <architecture>

== 4.2 The Distributed Forward Pass

For one token with hidden state $x in RR^d$ at layer $l$, the router computes logits over
all $E$ experts and selects the top-$k$:

$ z = W_r x $ #h(1fr) (4.1)

$ I = "topk"(z, k), quad w_i = "softmax"(z)_i quad "for" i in I $ #h(1fr) (4.2)

Each expert $E_i$ is a small MLP (an up-projection with SiLU gating followed by a
down-projection):

$ E_i(x) = W_i^"down" thin "silu"(W_i^"up" x) $ #h(1fr) (4.3)

The MoE block's output is the routing-weighted sum over the selected experts:

$ y = sum_(i in I) w_i E_i(x) $ #h(1fr) (4.4)

This sum factorises across nodes. Let $c(i)$ be the node that owns expert $i$. Then each
node $j$ computes the partial sum over the experts it owns, and the central reduces them:

$ y = sum_(j) y_j, quad y_j = sum_(i in I, thin c(i)=j) w_i E_i(x) $ #h(1fr) (4.5)

Because the predicate $c(i)=j$ partitions $I$, the sum is exact, and the distributed output
matches an unsharded reference bit-for-bit. Each node zeroes the weights of experts it does
not own and maps the global index $i$ to a local slot, so a node holding $g$ experts runs
only $g$ expert forwards per request.

== 4.3 Model Loading and Sharding

No node ever materialises the whole model. The central opens the safetensors checkpoint and
reads every key *except* the expert projections, loading only the dense weights. Each
expert node reads only the $g$ expert slices it owns. Because the 3B checkpoint ships as
multiple shards, a thin shard-resolution layer maps each tensor to its shard via the
safetensors index, so the same loading path works for single-file and sharded checkpoints.
Each device also holds the full model file on disk, which serves as the slowest storage
tier for offloading (Chapter 6) and lets a node adopt any expert without a peer weight
transfer.

== 4.4 Communication

The expert data plane is HTTP. Per layer, the central sends each contacted node the hidden
state $x in RR^d$ (bf16) and the routing indices and weights, and receives a partial sum
$y_j in RR^d$ back, serialised as safetensors. For a single token this is a few kilobytes
per request, so the per-layer latency is dominated by one round-trip plus the expert
compute, not by bandwidth. Requests to different expert nodes are issued in parallel.

= Chapter 5: Expert Placement

== 5.1 Problem Formulation

Placement assigns each expert to a node. The goal is to minimise expected generation
latency subject to a hard per-device memory budget:

$ min_S quad P_95(S) + beta C(S) slash T + mu V(S) $ #h(1fr) (5.1)

where $P_95(S)$ is the 95th-percentile per-token latency of placement $S$, $C(S)$ is the
one-time cost of moving experts to new owners (amortised over a horizon of $T$ tokens),
$V(S)$ is the total memory violation in bytes, and $beta, mu$ are weights. The memory term
is enforced as a *hard* constraint during search; a candidate that exceeds any node's
budget is rejected outright, matching the report's "subject to the memory capacity of every
tier".

== 5.2 Cost Model and Resource Perception

Evaluating a placement needs a per-device cost model. Each device carries a profile with
its execution type (GPU or CPU), compute rate, disk bandwidth, and network round-trip time.
The latency of serving a token at a node is modelled as a fixed cost plus a per-expert cost,
calibrated on the hardware and then corrected online from observed samples. Round-trip
times are measured per node (expert round-trip minus server compute) and fed back into the
planner, so placement reacts to actual network conditions rather than a static estimate.
Following CoMoE, the resource model smooths noisy measurements with an exponentially
weighted moving average, derives a per-device stability score from the rolling volatility of
each resource, and quantifies heterogeneity as the normalised difference between a device
and its peers; the latter is used as a conservative tie-breaker when the placement cost is
otherwise equal.

== 5.3 The Placement Search

The search space is the set of assignments $S : "expert" -> "node"$, subject to each node's
memory budget. mixup finds a good assignment in two stages.

*Seed.* A greedy *frequency* pass ranks the experts by their observed activation frequency
and assigns them, hottest first, to the fastest node with remaining budget, balancing the
expected served load. This puts the hot experts on the fast devices from the start, so the
local search begins near the optimum rather than at a uniform guess.

*Improve.* A *latency* pass then hill-climbs. It sweeps over every expert $e$ and every other
node $d$, and for each candidate move $e -> d$ evaluates it against the objective of
Equation 5.1. A move that would push any node over its byte budget is rejected outright,
since the budget is a hard constraint, not a penalty term. Otherwise the move is accepted only if
it strictly improves the objective, and the sweep repeats until a full pass makes no
improving move, i.e. a local optimum.

Evaluating the objective samples tokens from the recorded activation statistics, computes
each sampled token's per-layer latency under the candidate assignment through the cost model
(Equation 3.4), and takes the 95th percentile; it then adds the amortized churn of the moved
experts and the memory-violation penalty. The search is deterministic: a fixed seed and a
fixed iteration order mean the same inputs always produce the same placement.

A separate *least-loaded* policy handles membership changes, rebalancing experts evenly when
a node joins or leaves; it does not optimise latency because it runs before activation
statistics exist.

== 5.4 Dynamic Replanning and Churn

Placement is recomputed, not static. The leader records activation statistics from the
router during generation and, once a minimum token threshold is crossed, re-places experts
with the latency policy. Replanning is periodic thereafter, so placement tracks drifting
activation patterns. Because moving an expert costs a full reload from disk, the churn term
$C(S)$ amortises that cost over the expected horizon, so the planner moves an expert only
when the latency gain outweighs the reload. In the absence of a memory budget, the
optimiser (correctly) places every expert on the single fastest node; the budget is what
forces a heterogeneous spread.

= Chapter 6: Tiered Expert Offloading

== 6.1 Storage Tiers and Ladders

When a node is assigned more experts than its fast memory can hold, the surplus must live
on a slower tier. A GPU node has the ladder GPU → CPU memory → disk; a CPU-only node has
CPU memory → disk. This disk tier is mixup's extension of CoMoE's GPU-to-CPU ladder; CoMoE
itself has no disk tier, so it is limited to a model that fits in CPU memory. Disk is a
capacity tier only: an expert is never executed from disk; it is first loaded into the
execution tier. Each node keeps a byte budget for its execution
tier, and the store evicts the least valuable resident expert whenever a new load would
exceed it.

== 6.2 Eviction

Eviction uses a score adapted from CoMoE that weighs predicted *inactivity* against
*recency* and *importance*:

$ S_"evict"(e) = (1-delta)(1-p(e)) + delta (lambda 1/f_"recent"(e) + (1-lambda) 1/I(e)) $ #h(1fr) (6.1)

where $p(e)$ is the predicted probability that expert $e$ fires again soon, $f_"recent"(e)$
and $I(e)$ capture recency and importance, and $delta, lambda$ mix the terms. Experts with
the highest score are evicted first. Loading is lazy and on demand: a miss loads the
expert's slice from the model file and enforces the budget, so correctness never depends on
the eviction policy; it only affects how often disk reloads occur.

== 6.3 Prefetching and Prediction

To hide load latency, the leader predicts which experts will be needed at the next layer
and piggybacks a prefetch hint (a per-expert activation probability) on each expert
request. A node prefetches an expert only when its predicted probability clears an adaptive
threshold:

$ theta_"pre"(t) = theta_"base" S_b(t) (1 + delta M_"avail"(t) slash M) $ #h(1fr) (6.2)

where $S_b(t)$ is bandwidth stability and $M_"avail"(t)$ is the spare execution-tier memory:
more free memory lowers the threshold and makes prefetching more aggressive. The predictor
is a per-expert binary classifier trained online on the leader from the actual top-$k$
labels; a logistic-regression predictor reaches a top-3 accuracy of 0.78 on real generation
and is used by default, while a two-layer MLP performs comparably but does not justify its
extra cost. A prefetch miss falls back to a blocking load, so prediction affects throughput
only.

= Chapter 7: Fault Tolerance

== 7.1 Failure Detection

Nodes form a membership group and exchange pings in a SWIM-style gossip loop. A peer that
misses a direct ping is probed indirectly through another node, and is declared dead only
after both time out within a grace period. The suspect timeout is generous so
that a node busy reloading experts is not falsely evicted during a multi-second torch load.

== 7.2 Leader Election

The central node is also the cluster leader. Leadership is assigned by a monotonic epoch
with a GPU-first priority: when the leader dies, a surviving node claims the next epoch,
with GPU nodes preferred so that the dense model keeps running on an accelerator. Because
the leader owns its own experts (leader-as-owner), promotion does not shed experts, and a
promoted CPU node can serve the whole model, slowly but correctly.

== 7.3 Replicas and Backup Promotion

Each expert carries a backup on a different node. When a node is declared dead, its experts'
backups are promoted, so the surviving nodes absorb the load without re-sharding the whole
model; only experts whose backup is also unavailable fall back to least-loaded
re-placement. A restarted node announces itself with a fresh incarnation, and the leader
re-admits it and hands it back a share of experts.

== 7.4 Commit-before-emit

To avoid duplicated output across a failover, the leader commits each generated token to a
quorum before emitting it. A token is emitted only after a majority of nodes acknowledge
it, and on failover the new leader resumes generation from the last committed watermark,
regenerating at most the in-flight token. This keeps the KV-cache ledger consistent with
the emitted prefix without the full machinery of a replicated log.

= Chapter 8: Evaluation

== 8.1 Setup

The system is evaluated on a five-node cluster of two GPU nodes and three CPU-only nodes,
all containers on one machine (an RTX 5060 laptop GPU shared by the two GPU nodes). Each
node carries a per-device expert budget; the GPUs get a tight budget so that offloading is
exercised, and the CPUs get enough to hold their share in RAM. Metrics are recorded per
expert round-trip (compute, network, serialisation), per layer (dispatch and reduce), and
per generation, and expert residency is sampled throughout each run. @tab-devices lists the
device specifications and @tab-models the three model scales; the largest (14.3 B) is several
times the cluster's fast memory, so it probes how throughput, offloading, and recovery scale
with the model.

#figure(
  table(
    columns: 4,
    align: center,
    table.header([node], [execution], [hardware], [memory]),
    [gpu-0 (leader)], [GPU], [RTX 5060, bf16], [4 GB VRAM],
    [gpu-1], [GPU], [RTX 5060, bf16], [4 GB VRAM],
    [cpu-0], [CPU], [4 cores, fp32], [5 GB RAM],
    [cpu-1], [CPU], [4 cores, fp32], [5 GB RAM],
    [cpu-2], [CPU], [4 cores, fp32], [5 GB RAM],
  ),
  caption: [The five-node cluster's device specifications.],
  kind: table,
) <tab-devices>

#figure(
  table(
    columns: 8,
    align: center,
    table.header([model], [total], [active], [experts], [top-k], [layers], [hidden], [fp16]),
    [Granite 1B-A400M], [1.3 B], [400 M], [32], [8], [24], [1024], [2.6 GB],
    [Granite 3B-A800M], [3.3 B], [800 M], [40], [8], [32], [1536], [6.6 GB],
    [Qwen1.5-MoE-A2.7B], [14.3 B], [2.7 B], [60], [4], [24], [2048], [27 GB],
  ),
  caption: [The three model scales.],
  kind: table,
) <tab-models>

The evaluation runs on a single machine rather than a physically distributed cluster, and
this is intentional. The framework does support multi-host deployment (nodes are
addressed by host and port and driven over SSH or Tailscale), but the physical testbed at
hand (two Raspberry Pi 4 nodes with 8 GB of RAM) was reachable only over a Tailscale
overlay, whose wide-area round-trip latency (tens to hundreds of milliseconds) dwarfed the
millisecond-scale expert round-trips and would have swamped every placement and fail-over
measurement. The heterogeneous pool is therefore emulated as containers on one host, with
per-node CPU, memory, and GPU budgets, which isolates the placement, offloading, and
fault-tolerance behaviour from the network. Because the in-cluster round-trip measured here
(~4 ms) is representative of a fast shared link, the results carry over to the intended
deployment (several machines on a single LAN), where the network contributes only a few
milliseconds rather than a wide-area overlay's latency.

== 8.2 Generation Throughput

@tab-throughput reports generation throughput. The 1B model sustains 2.4–2.8 tokens per second and
the 3B model 0.8–1.3, reflecting roughly double the per-expert compute for the larger model.
The 14.3 B Qwen model drops a further order of magnitude to 0.26–0.35 tokens per second: its
experts overflow the cluster's fast memory (residency 7–29%), so every token pays disk
reloads rather than near-memory compute.

#figure(
  table(
    columns: 6,
    align: center,
    table.header([scenario], [tokens], [n], [mean], [p50], [range]),
    [small (1B)], [32], [15], [2.42], [2.48], [1.67–2.59],
    [medium (1B)], [128], [10], [2.80], [2.79], [2.72–2.91],
    [large (1B)], [512], [5], [2.68], [2.66], [2.58–2.76],
    [small (3B)], [32], [15], [0.83], [0.75], [0.45–1.32],
    [medium (3B)], [128], [10], [1.06], [1.08], [0.50–1.40],
    [large (3B)], [512], [5], [1.25], [1.27], [0.94–1.45],
    [small (Qwen)], [32], [15], [0.35], [0.35], [0.31–0.40],
    [medium (Qwen)], [128], [10], [0.32], [0.33], [0.29–0.36],
    [large (Qwen)], [512], [5], [0.26], [0.26], [0.25–0.27],
  ),
  caption: [Generation throughput (tokens/second) across the three model scales.],
  kind: table,
) <tab-throughput>

== 8.3 Expert Compute and Network

@tab-roundtrip breaks down the mean per-expert round-trip. Expert server compute roughly doubles
from the 1B to the 3B model (3.7 ms to 6.8 ms), while network round-trip time stays
comparable (3.3 ms to 4.1 ms), so the compute-to-communication ratio shifts as the model
grows. The Qwen model is an order of magnitude further out: its server time is 64.5 ms
because most expert requests miss the cache and pay a full disk reload, while its network
term stays at 5.2 ms. GPU nodes serve more requests than CPU nodes, since the planner routes hot
experts to the faster devices.

#figure(
  table(
    columns: 6,
    align: center,
    table.header([model], [server], [network], [serialise], [deserialise], [total]),
    [1B-A400M], [3.65], [3.25], [0.99], [0.21], [6.91],
    [3B-A800M], [6.78], [4.10], [1.81], [0.25], [10.88],
    [Qwen 14.3B], [64.51], [5.19], [1.99], [0.21], [69.70],
  ),
  caption: [Mean per-expert round-trip time (ms) by phase.],
  kind: table,
) <tab-roundtrip>

@roundtrip shows all three scales as a share of the total. The 1B round-trip is
communication-bound (network is 40%) and the 3B is compute-bound (52%); the Qwen round-trip
is overwhelmingly compute-bound (expert compute is 92% of the total) because disk reloads
dominate. Scaling the model grows expert compute (3.7 → 6.8 → 64.5 ms) far faster than
network (3.3 → 4.1 → 5.2 ms), since a request carries a single token's hidden state
regardless of model size. Serialisation is a fixed 12–14% of the Granite round-trips but a
mere 3% of Qwen's, because Qwen's compute term dwarfs the rest.

#figure(
  image("roundtrip.png", width: 80%),
  caption: [Composition of the per-expert round-trip (compute, network, serialisation,
    deserialisation) for the three model scales. The 1B model is communication-bound, the 3B
    compute-bound, and the Qwen round-trip is dominated by a 64 ms compute term from disk
    reloads.],
) <roundtrip>

== 8.4 Fault Injection

@tab-fault reports fault-injection timings for all three models, each over 15 runs (medians
reported). Leader fail-over completes in about 11 seconds regardless of model size, since it is
dominated by the dense-model load on the promoted node. A single expert node's death is
detected and repaired in about 2 seconds at the two smaller scales but roughly 4 seconds at
14.3 B, where a 396 MB expert is slower to reassign. Re-admitting a restarted node takes
15–24 seconds, and
killing every expert node forces the leader to serve alone, which is the most expensive
recovery. In-flight requests at the moment of a leader kill are dropped (the client retries
against the new leader), but the commit-before-emit ledger limits the regenerated prefix to
the in-flight token.

#figure(
  table(
    columns: 4,
    align: center,
    table.header([scenario], [1B (32 experts)], [3B (40 experts)], [Qwen (60 experts)]),
    [leader fail-over], [11.17], [11.19], [10.69],
    [expert death (GPU)], [1.88], [1.90], [4.27],
    [expert death (CPU)], [1.80], [7.29], [1.58],
    [node rejoin], [15.48], [16.11], [24.29],
    [kill all experts], [7.53], [16.20], [15.19],
  ),
  caption: [Fault-injection recovery times (median seconds, 15 runs each).],
  kind: table,
) <tab-fault>

A timeline of a leader kill explains why fail-over takes roughly 11 s and why it is scale
independent. Failure detection dominates: a peer is marked *suspect* only after a direct
ping and an indirect probe both time out, and is declared dead only after a further 5 s
suspect grace period. The recovery itself, loading the dense model on the promoted node
(which keeps its own experts under leader-as-owner) and rebalancing, completes in about a
second. The timeouts are conservative: they trade slower detection for
immunity to the false positives that a busy node reloading experts would otherwise trigger,
which matters because a spurious fail-over would itself over-load the new leader.

== 8.5 Scaling Failure Recovery

A third, larger model probes how these timings scale with the model itself. Qwen1.5-MoE-A2.7B
(14.3 B total, 60 experts, top-4, roughly 27 GB in fp16) is too large for the cluster's fast
memory, so its residency falls to 4–21% and its CPUs, computing in fp32, take 53–77 ms per
expert. @tab-fault and @failover show how these timings scale with the model. Leader
fail-over stays at roughly 11 s regardless of size, because it is bound by failure detection and
the dense-model reload, not by the expert count. Expert death roughly doubles to 4 s at
14.3 B, because reassigning a 396 MB expert is slower than a 151 MB Granite expert; the 3B
CPU-death outlier (7.3 s) reflects the roughly ten experts that node happened to own when it
was killed. Node rejoin climbs to roughly 24 s and is bimodal, with 6 of 15 runs exceeding
the 120 s poll window, because the larger experts reload slowly and unstably on restart.
The picture that emerges is that failure recovery is detection-bound, and therefore
model-independent, only until the model is large enough that expert reassignment and reload
dominate, at which point the offloading cost of Chapter 6 reappears in the recovery path.

#figure(
  image("failover_scaling.png", width: 85%),
  caption: [Median failure-recovery time versus model size. Leader fail-over is flat
    (detection-bound), while expert reassignment and node rejoin grow once the model's experts
    no longer fit the cluster's fast memory.],
) <failover>

== 8.6 Offloading Budget Sweep

To quantify the cost of offloading, the per-GPU expert budget is swept from 300 MB to
1.5 GB while the 3B model generates 128-token sequences. @tab-budget and @budget show a
sharp cliff. At 1.2 GB, the size of the eight experts a GPU is expected to hold, the GPU
keeps over 84% of its experts resident and sustains 1.57 tokens per second. Below the
cliff, the GPU can hold only a fraction of its experts, resident occupancy falls under 50%,
per-expert compute time more than doubles as disk reloads interleave with computation, and
throughput drops by up to 40%. Above the cliff the returns diminish, confirming that the
cliff is the correct operating point for capacity planning. The 14.3 B Qwen model sits
permanently below this cliff: at any budget its 27 GB footprint overflows the cluster's fast
memory, so its residency stays at 7–29% and its throughput at 0.26–0.35 tokens per second, making
the offloading regime permanent.

#figure(
  table(
    columns: 5,
    align: center,
    table.header([GPU budget (MB)], [throughput (tok/s)], [GPU resident %], [server (ms)], [mode]),
    [300], [1.10], [18], [7.22], [offloading],
    [600], [1.04], [31], [8.28], [offloading],
    [900], [0.97], [42], [8.23], [offloading],
    [1200], [1.57], [84], [4.06], [resident],
    [1500], [1.71], [96], [3.55], [resident],
  ),
  caption: [Offloading budget sweep on the 3B model (128 tokens, 10 runs each).],
  kind: table,
) <tab-budget>

#figure(
  image("budget_sweep.png", width: 85%),
  caption: [Throughput and GPU expert residency as a function of the per-GPU expert budget.
    A sharp cliff separates the offloading regime (below 1.2 GB) from the resident regime.],
) <budget>

== 8.7 Cold Start and Warm-up

The expert store starts cold: at the beginning of a generation every expert lives on disk
and is loaded on first use. @warmup shows the effect on per-expert server time over
the course of a generation. The first eight tokens run at 22–24 ms of expert compute for the
Granite models (an order of magnitude above their 3.5–6.6 ms steady state) and at 156 ms
for Qwen, whose steady state is 63 ms because even the warmed cache cannot hold the 27 GB
model, so a share of every token's experts is still paged from disk. Within a few tokens the
resident working set forms and the store settles. The same effect appears per-layer: the
first layer is the slowest of any layer, since that is where every expert makes its first
appearance. This is exactly the pattern the predictive prefetch of Chapter 6 is designed to
hide, and why a prefetch miss that falls back to a blocking load shows up as a cold-start-
style stall.

#figure(
  image("warmup.png", width: 80%),
  caption: [Per-expert server time versus token position. The first tokens are an order of
    magnitude slower while the expert cache warms from disk; Qwen's curve stays high because
    its cache never covers the whole model.],
) <warmup>

== 8.8 Tail Latency

The cost of offloading is concentrated in the tail rather than spread uniformly. The median
expert server time is 2–5 ms, but the 99th percentile reaches 40–93 ms, a 20–40× tail,
because a request that misses the resident cache pays a full disk reload of the expert's
weights. This is the same cliff as the budget sweep, visible in the latency distribution
instead of the aggregate throughput: memory pressure does not slow every request; it
injects occasional long stalls into the token stream, which is what a latency-sensitive
client actually experiences.

== 8.9 Load Distribution

Placement concentrates work on the faster devices, but how much depends on the model. In
the 1B run the two GPUs serve 63% of all expert requests (254 k of 404 k), with the three
CPUs splitting the remainder. In the 3B run the GPUs serve only 45% (284 k of 628 k): the
larger model has more experts than the tight GPU budgets can hold, so a greater share of
expert computation is forced onto the slower, memory-rich CPUs. This is the placement-side
mirror of the offloading cliff: memory pressure on the GPUs directly shifts load to the
CPUs, which is the capacity trade-off the planner is designed to make.

= Chapter 9: Summary, Conclusions, and Future Work

== 9.1 Summary

This report presented mixup, a framework for serving a single, unmodified Mixture-of-Experts
model across a heterogeneous cluster of GPUs and CPUs. Three components work together: a
latency-aware placement planner that assigns experts to devices under hard memory budgets;
a tiered expert store that offloads experts to slower storage and reloads them on demand
with predictive prefetch; and a gossip-based fault-recovery layer that detects node death,
elects a new leader, promotes backups, and re-admits restarted nodes with commit-before-emit
logging.

== 9.2 Conclusions

The evaluation shows the three components behave as designed. Placement converges to a
budget-constrained, latency-aware assignment that spreads experts across the heterogeneous
pool and puts hot experts on fast devices. Fault injection recovers from a leader loss in
about 11 seconds independent of model scale, but the recovery of expert state grows with the
model: expert death rises from about 2 seconds at 1.3 B and 3.3 B to about 4 seconds at
14.3 B, and node rejoin degrades to about 24 seconds with a substantial timeout tail once
the experts no longer fit fast memory. The budget sweep reveals a crisp offloading cliff at
the point where a GPU's budget no longer covers its expected expert set: below it,
throughput falls by up to 40% and per-expert compute more than doubles as disk reloads
dominate. Together these results quantify both the feasibility of heterogeneous MoE serving
and the cost of memory pressure, in steady state and in the recovery path, giving
a concrete basis for capacity planning.

== 9.3 Future Work

Several directions remain. *Expert aggregation*, the half of CoMoE that mixup
excludes, is the most direct route to serving larger models: merging similar experts into
principal experts, or switching between precomputed model variants as memory changes, would
trade a little quality for a large footprint reduction, following CoMoE's reported 70%
memory saving @li2025comoe. *Expert-substitution error correction*, serving a similar
resident expert on a prefetch miss instead of blocking on a disk load, would smooth the
offloading regime below the cliff. A standby copy of the main weights on every node would
let any node take over as leader without a dense-model load, shrinking the 11-second
fail-over. *A compiled implementation* of the hot path (the dispatcher, the tiered expert
store, and the gossip loop, which are currently Python) in a systems language such as Rust
or Go would remove the per-request serialisation and scheduling overhead identified in
Section 8.3 and push throughput well beyond the current 0.8–2.8 tokens per second.
Intra-node expert parallelism and a higher-performance transport (gRPC or a raw TCP data
plane) would reduce per-layer latency further. Finally, the evaluation should be repeated
on a genuinely distributed cluster over a low-latency network: the framework already
supports multi-host deployment, and two Raspberry Pi nodes are available, but they were
reachable only over a Tailscale overlay whose wide-area latency made cross-node inference
unrepresentative. Running the same experiments across several machines on a single LAN,
where the round-trip time matches the ~4 ms measured here, would exercise the placement,
offloading, and fail-over loop under real, independently-measured resource profiles.

= References

#bibliography("refs.bib", style: "ieee", title: none)
