# Do role differences turn into variety within each role?

**OPEN — within TWOSTORIES, before tabulating sampled labels.** A less predictable answer to a single role is compatible with a *smaller* repertoire of answers overall. A distinction suggested by the work in RELATED.md is between broadening within a condition and the strength of a specific input's influence. We already know the signs of the unconditioned information differences at the first and last position in CHANNEL. The label and agreement decomposition here is new to these trials.

For a fixed question let s,n be distributions of an answer feature under the two roles. Define variety by disagreement of two independent draws. Use the binary feature "a past history according to both readers" on the visible sampled answer in TWOSTORIES. Pointwise disagreement for a fixed role is one minus its probability of collision. Draw roles with equal probability. For m=(s+n)/2,

    total D = 1−m·m
    within W = 1−(s·s+n·n)/2
    between B = (s−n)·(s−n)/4
    D = W+B.

For the binary feature B equals half the squared difference of history rates. A single consistent reversal of the speakers can preserve B. A constant change in prevalence can affect D. This identity is accounting and does not establish a resource transferred between functions.

Reuse the three original independent draws from the role mixture M per prompt. For two distinct draws i,j write e=1 if their feature agrees and zero otherwise. Let d be the signed posterior difference as in TWOSTORIES. Use all three unordered pairs. Then 1−e estimates D and e d_i d_j estimates B because E[d 1(feature=x)] = (s_x−n_x)/2. Estimate W by subtraction. These estimates average before any inequality test. Negative estimates are possible. Report both individual role varieties by estimating each collision with e(1±d_i)(1±d_j), also ordered-pair means. This avoids squaring noisy prevalence estimates. Include the treatment on every mask, regardless of preservation failures.

Predict that the pulse will increase W by ≥.025 and decrease B by ≥.025 on both models. Test broader variety separately by requiring D to increase by ≥.025. A shift from between to within at comparable total is possible. For each signed contrast require a positive lower limit for direction, using .025/6 across three contrasts and two families separately on simulation and the original topic draws. With the triplet as one observation D lies in [0,2/3] for any binary label and B lies in [−1/3,1] by the vertex argument in TWOSTORIES (or directly with at most one matching pair in a split triplet). W lies in [−1,1]. Scale the paired differences by those range widths to apply BINARY. These predictions concern only these sampled short responses under a fixed label convention. Report the sensitivity to using one vote. On the same samples also report the decomposition for equal first generated tokens, with no labels or selection. D then lies in [0,1]. A wider range of responses, background randomness and damaged generation can have similar consequences. The original preservation and control gates remain unchanged.

In acute/ use python diversity.py test and python diversity.py H R with the same tokenizer paths as TWOSTORIES. The fixture tests every grouping of three messages into three or fewer feature values, with disjoint role supports and with overlapping supports. For the first-token diagnostic use the same whole-message posterior d, since the feature is a function of those messages. The simulation lower limit for each separate role uses a conservative range of four. The reported component estimates may be noisier than direct calculation at the first step.

### Gemma

In acute/ use python diversity.py H at d3e88ef with PAIRS set. H agreement .97597 over 11,196 distinct sampled fragments. With the labels jointly required, clean to full, D .3420 to .3385, W .2638 to .3368, B .0782 to .0017. The adjusted lower limits for B loss are .0191 by topic and −.0364 by simulation, for W gain −.0206 and −.0579. The separation could be considerably larger than .0017. Taking the first column alone even gives a negative estimate of B, −.0034, which cannot be the underlying value. Keep the failures. The total variety of first generated tokens increases .0790, with .1125 more within-role variety. This measures lexical variation under the fixed role assignment and includes all tokens regardless of sense. Two sign draws increase W on history more than full.

### Qwen

On 31180ac draws run python diversity.py R here in acute/. H agreement .97871 over 11,881 displayed fragments. For packet 7 count newline-delimited JSON records. Index 617 contains U+2028 inside the JSON string, which splits into two pieces under Python splitlines(). There are 990 numbered responses, both readings have 990 labels. D .45660 to .43229, W .35010 to .35448, B .10650 to .07782. Respective signed simulation lower limits −.10529, −.12232, −.05558. No overall widening or reliable between-to-within shift across both architectures.
