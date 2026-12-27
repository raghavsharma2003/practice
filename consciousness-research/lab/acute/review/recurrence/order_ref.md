# Blind review of COMMUTE

I found no counterexample to the two graph claims under deterministic fresh calls and exact state identity. I used only the locked descriptions and graph definitions, with fabricated graphs throughout. This checks the logic of the eight indicators. It does not certify inference determinism, ratings, observed results, shortest witness selection or statistical decisions.

## Independent check

For a given boundary question, the first interior symbol has two choices. Every subsequent interior symbol is forced by the exclusion of the boundary and immediate repeats. There are 14 first returns and 182 ordered pairs of distinct returns. The referee filters a Cartesian product of interior strings, then walks both concatenations from each reachable unequal state. An unresolved transition on either required walk fails. A merger at any step of BA suffices, since the remaining common choices preserve equality. A successful AB puts the first edge of A on a cycle, so that edge has masked ballots.

Each excursion contributes a path from the same question back to itself. Adding the two multisets of directed edges and one common probe edge proves adjacent-pair equality. For example, the question strings 010201 and 020101 include the boundary and final probe and have matching directed pairs. Their triples differ. The contrast can depend on longer context and the replies generated along the way. The merged probe is constrained only to agree between branches. No particular semantic category follows for it.

The erasure referee counts binary words of length n, the number of expanded unequal states, with both terminals absorbing for counting. Any reachable merger can be hit within n steps by deleting repeated-state detours. The states with zero merging words therefore form a closed set containing the frontier. A second count asks how many length-n words reach that set. Zero certifies the desired property at the chosen root. Conditional probability at least ε for each next question then gives a merger probability of at least εⁿ per n-step window, even with history dependence. The lock's shorter bound using the longest nearest-merger distance is valid too.

## Counterexamples to shortcuts

* Consider four unequal states with previous questions 0, 1, 0, 2 in ring order. The ring edges use 1, 0, 2, 0 and every other edge merges. From the first state A = 10 and B = 20 witness the effect. Giving each off-ring choice conditional probability 2^(-t-1) on turn t starting at 1 leaves at least one half probability of staying on the ring forever by the union bound. Strict positivity at each turn alone is insufficient. The uniform positive floor matters.
* Redirect the unused edge out of the second state to a closed class of unequal states. The original BA still merges immediately, but a policy with a uniform floor has a positive chance to enter that class. Certifying the loop requires checking its exits. Conversely, an unresolved route available only before entering the loop cannot defeat the local certificate.
* Both 0-boundary states of the original ring can support witnesses with opposite scripts. Give the first scored C display votes AU and the other UD, with HH on both F displays. Each individual reader then has a forward witness, while no witness has joint approval. Aggregate over witnesses only after testing all requirements on the same witness. One origin can also qualify in both directions.

## Reproduction

Run `python order_ref.py --test`. Tests passed on 546 constructed script examples across all boundaries, vote disagreements, length and merger boundaries, and all 15,625 two-choice transition tables over three vertices with two possible terminals. The erasure count agrees with explicit transitive reachability on every table.
