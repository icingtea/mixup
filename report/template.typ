// template.typ — shared setup and helpers for the mixup B.Tech report.
//
// Format (per Report Format.docx "Inside of thesis"):
//   - A4, margins top 3 cm / bottom 3 cm / left 4 cm / right 2 cm
//   - Times New Roman 12 pt (Liberation Serif = metric-compatible clone)
//   - 1.5 line spacing, single-sided, justified
//   - page numbers at bottom centre (roman for front matter, arabic for chapters)

// ---- Metadata (edit here) ----
#let project-title = "mixup: A Framework for Distributed Mixture-of-Experts Inference with Expert Offloading and Fault Tolerance"
#let university = "Shiv Nadar University, Delhi NCR"
#let institution = "Shiv Nadar IOE"
#let department = "Department of Computer Science and Engineering"
#let degree = "Bachelor of Technology"
#let field = "Computer Science and Engineering"
#let month-year = "November, 2026"
#let supervisor-name = "<Supervisor Name>"
#let supervisor-designation = "<Designation>"
#let student = "Name of the Student1: (Roll No. XXXXXX)"

// A centred, bold front-matter heading (Certificate, Declaration, …).
#let front-heading(title) = align(
  center,
  block(above: 0pt, below: 1.4em, text(weight: "bold", size: 14pt)[#title]),
)

// An underlined blank line for names / signatures.
#let sig-line = box(width: 8cm, height: 0.5em, stroke: (bottom: 0.4pt))

// The Shiv Nadar letterhead used on the certificate page.
#let letterhead = [
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 1em,
    [
      #text(weight: "bold", size: 16pt)[SHIVNADAR]\
      #text(weight: "bold", size: 12pt)[I  UNIVERSITY  I]\
      #text(size: 7.5pt)[INSTITUTION OF EMINENCE DEEMED TO BE]\
      #text(size: 7.5pt)[DELHI NCR]
    ],
    align(
      right,
      [
        NH-91, Tehsil Dadri\
        Gautam Buddha Nagar\
        Uttar Pradesh – 201314, India\
        Tel: +91-120-7170100\
        +91-120-2662002\
        #v(0.4em)
        Date: 28 Nov 2025
      ],
    ),
  )
  #v(0.4em)
  #line(length: 100%, stroke: 0.6pt)
]
