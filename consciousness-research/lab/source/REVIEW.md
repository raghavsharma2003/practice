# Fault checks before collection

Three AI reviewers saw the frozen design and selected files without any results. Their objections led to these checks before scoring.

- Cache and intervention at e2e6ada. Synthetic HF layer tests found no fork mixing or suffix leak. Check prefix widths and mask, softcap, unidirectionality and actual float32 update norms. The development attributes in LOCK.md refer to tri.py, not every exploratory script. Alex, green and yellow occur in earlier explorations. The combinations in worlds.py are new, the entire vocabulary is not.
- Assignment bound at e2e6ada. See SELECT.md. Query-dependent mixture weights remain possible even if the full-vocabulary endpoint passes. A comparison of the three relation means alone can hide fixed lexical preferences. Inspect full sets of individual flips. The two alternative rankings distinguish a first-person referent from another individual. Neither is a measure of specific vulnerability of a model's default persona.
- Statistics at 6ab9d1d. Donor ordinals were being scored against the recipient order. Reverse the ordinal reference for that intact control. Require both intact controls to pass the 80% ordinal check. For the composited memories always archive agreement with both orders. Relational labels do not depend on record order. This ambiguity was resolved before any held data were collected.
