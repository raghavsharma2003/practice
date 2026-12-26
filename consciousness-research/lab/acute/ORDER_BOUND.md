# How far from a common preference shift?

**OPEN — sensitivity bound for ORDER.md.** A blinded mathematical reviewer derived the following argument given only the question. It uses the order of likelihood ratios, independent of their scale. This is a mathematical result about assignment and total variation. Priority and the research interpretation are separate issues.

## Bound

Let u and v denote two reference laws on a finite set of messages. A score f orders them optimally for the two-message assignment. In particular f(i)≤f(j) implies u(i)v(j)≤v(i)u(j) except where both products are zero. Let p and q denote the actual class laws, and g their optimal score. Write a=TV(p,u), b=TV(q,v), R=AUC(g)−AUC(f) under p and q, including half credit for ties.

    R ≤ 1 − max(1−a−b,0)².

Consequently, for **every** reference pair on which the old decoder is optimal,

    (a+b)/2 ≥ (1−sqrt(1−R))/2.

This includes the entire family of arbitrary shared reweightings and common positive powers in ORDER.md. Apply the inequality to one prompt at a time. The inverse is convex and increasing, so a lower confidence endpoint on the average regret also bounds average distance after inversion. Use the simulation endpoint for the fixed-bank statement and retain the separate topic limits. Do not use a noisy point estimate as a certified lower bound. Reverse distances have the opposite reference decoder.

## Proof

For any two nonnegative measures U,V define

    J(U,V) = ∑ᵢⱼ U(i)V(j) [sign(g(i)−g(j)) − sign(f(i)−f(j))]/2.

The kernel is antisymmetric and at most one. J(p,q)=R. For nonnegative functions A and B,

    J(Au,Bv) ≤ (∑ᵢ A(i)v(i)) (∑ⱼ B(j)u(j)).

Indeed, a positive contribution requires f(i)≤f(j) and therefore u(i)v(j)≤v(i)u(j). Also J(hu,hv)≤0 for any nonnegative h, since common multiplication preserves optimal order, including ties. Neither observation requires normalizing the measures.

Write k=1−a−b. The case k≤0 is immediate. For k>0 write the coordinatewise overlaps of the actual and reference laws as Fu=min(p,u), Gv=min(q,v), taking zero ratios on zero denominators. Then 0≤F,G≤1 and the masses of these overlaps are 1−a and 1−b. Set h=FG, x=∑hu and y=∑hv. The mass outside the product of overlaps can contribute at most 1−(1−a)(1−b). It remains to bound J(Fu,Gv) by (1−a)(1−b)−k².

* If x,y≤k split both F and G into h and their remainders. The common part contributes at most zero. The crossed inequality above and ∑(F−h)v≤b, ∑(G−h)u≤a bound the other three terms by ay+bx+ab. This is at most (a+b)k+ab = (1−a)(1−b)−k².
* If x≥max(k,y), split F only. J(hu,Gv)≤ay by subtracting the common h part of G. The remainder is at most (1−a−x)(1−b) by its mass. The sum is at most (1−a)(1−b)−xk, as required.
* If y≥max(k,x), exchange the class labels and negate both rankings. This preserves the regret and exchanges x with y.

The cases exhaust all possibilities. Equality is approached on three outcomes ordered low to high by f. For 0<e<1 take p=(e,1−e,0), q=(0,1−e,e). Let u and v approach (e/2,1−e,e/2) from opposite sides by moving a vanishing mass toward high in u and toward low in v. All unequal actual pairs are reversed, R=2e−e², and a+b tends to e. Zeros can be approached by positive masses. This proves sharpness in the limit without implying that any observed model is close to the limiting family.

## Why zero is insufficient

On three outcomes take v uniform, u proportional to (1,2,2048). Let p=(.01,.49,.50) and q=(.49,.26,.25). Both likelihood-ratio orderings strictly increase. Both regrets are zero. But for any common positive power and common preference the high-to-middle odds ratio must equal the tenth power of the middle-to-low ratio. This is false here. If a+b≤.20 then (.49−a)(.49−b)≥.49×.29 and the middle-to-low ratio is at least .49×.29/(.21×.46)>1.47. The high-to-middle ratio is at most .46/(.05×.29)<32, while 1.47 to the tenth power exceeds 32. Thus even exact two-way rank preservation is compatible with average TV distance above .10 from this tilt family.

Run python order_bound.py test in acute/ here for all 614,656 ordered quadruples of distributions on three atoms at denominator six, 10,000 continuous draws, 999 limiting constructions and the nonlinear example. Run python order_bound.py H R after order_stats.py on the 5bd32cb worker results. The reported numbers are lower bounds on mean TV distance obtained from first-token regret, simulation lower limits and topic lower limits respectively.

## Independent challenge

A second blinded reviewer found a counterexample to conflating the two experiments. Merge the first two and last two outcomes into first-token groups under p=(.01,.49,.40,.10) and q=(.20,.10,.60,.10). Apply shared whole-message weight (10,1,1,1). This reverses preference at the first-token level and gives first-token regret 2.1/2.8−.59/1.09 ≈ .209, although whole-message regret and distance to the exact common whole-message tilt are zero. First-token bounds only concern first-token laws. Run python order_bound.py test here, which includes this example. The other direction, common local shifts altering whole-message rankings, also remains possible. Flag any impossible lower endpoint above one instead of inverting it or clipping triplet values. The limiting construction also gives equality for the general optimal-score theorem if u=v at the midpoint and f is retained as a strict ordering, since all rankings are then optimal in the source.

## Prior work checked on 26 December 2026

The quadratic form itself has direct precedents. [Sadasivan et al., §4 Theorem 1 and Appendix C](https://arxiv.org/pdf/2303.11156#page=11) bound any detector by 1/2+d−d²/2 with d=TV(p,q). Apply this to g and −f to get R≤2d−d². It implies the displayed result when d≤a+b, including u=v, but d can be large even at a=b=0. [Melot, Proposition 4.2](https://arxiv.org/pdf/2409.12502#page=14) gives a related sharp Gini versus Hoover envelope. Under q, the likelihood ratio p/q has Hoover index d and Gini coefficient twice optimal AUC minus one for shared positive support.

An exact finite analogy is weighted inversions of jobs ordered by the ratio of weight to processing time. Use p for weights, q for times. [Lindermayr and Megow, §§2.3–2.4, especially pp. 7–8](https://arxiv.org/pdf/2202.10199#page=5) give a bound of 2b in this normalization when changing times alone. [Agarwal, Theorem 11](https://jmlr.org/papers/volume15/agarwal14b/agarwal14b.pdf#page=11) gives the posterior inversion identity, including ties. [Menon and Williamson, Proposition 17 and Corollary 34](https://jmlr.org/papers/volume17/14-265/14-265.pdf#page=35) connect optimal ranking to discrimination of swapped product distributions. These are established foundations. The question left by the bounded search is simultaneous separate perturbations of both class laws with the sharp constant for transferring an optimal ranking. No priority claim.
