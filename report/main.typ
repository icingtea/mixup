#import "template.typ": *

// ---- Base page / text setup (inside-of-thesis spec) ----
#set page(
  paper: "a4",
  margin: (top: 3cm, bottom: 3cm, left: 4cm, right: 2cm),
  number-align: center + bottom,
)
#set text(font: "Liberation Serif", size: 12pt)
#set par(justify: true, leading: 1.5em)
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
  #v(1.2cm)
  #text(weight: "bold", size: 16pt)[#project-title]

  #v(1.6cm)
  Project Report Submitted in Partial Fulfilment of the\
  Requirements for the Degree of

  #v(0.8cm)
  #strong[#degree]\
  #emph[in]\
  #strong[#field]

  #v(1.0cm)
  Submitted by

  #student

  #v(1.0cm)
  Under the Supervision of

  #supervisor-name\
  #supervisor-designation

  #v(1.4cm)
  #university

  #department

  #v(1.6cm)
  #month-year
]

#pagebreak()

// ---- Certificate ----
#letterhead
#v(1.0cm)
#front-heading[Certificate]
#v(0.4cm)

This is to certify that the project titled “#project-title” is submitted by #student,
#field, #institution in the partial fulfilment of the requirements for the award of the
degree of #degree in #field. This work was completed under the supervision of
#supervisor-name. No part of this dissertation/report has been submitted elsewhere for
award of any other degree.

#v(2.0cm)

#align(right)[
  #supervisor-name\
  #supervisor-designation\
  #institution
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
#student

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

The system is evaluated across two model scales — a 1.3 B-parameter (400 M active) model
and a 3.3 B-parameter (800 M active) model — on a five-node cluster of two GPUs and three
CPUs. Fault-injection experiments show that leader fail-over completes in ≈11 s and expert
death is detected and repaired in ≈1.9 s, both independent of model size, while a budget
sweep reveals a sharp off-loading cliff: below ≈1.2 GB of resident expert budget per GPU,
expert latency grows ≈3× and throughput drops by up to 40%, quantifying the cost of
off-loading and guiding capacity planning.

// Transition to main body (arabic numerals), Chapter 1 = 1.
#counter(page).update(0)
#set page(numbering: "1")
#pagebreak()

// ============================ MAIN BODY ============================

= Chapter 1

== Introduction

Chapter content goes here.
