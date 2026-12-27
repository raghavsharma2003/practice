# Exact verification of the best directional score

Call `maximum(rows)` in `hindsight_ref.py` with integer triples. The result is twice the optimum. Run `python3 hindsight_ref.py --test` for a deterministic comparison with an independent solver on synthetic inputs.

Let $n$ count all rows. Twice the score is
$$n+\sum_i \operatorname{sgn}(v_i\cdot w).$$
Zero rows contribute only to $n$. Divide each other vector by its coordinate gcd and group both orientations of each primitive direction, weighting it by the difference of the two counts. Discard weights of zero.

A maximizing direction can avoid all remaining ties. Take opposite small perturbations in a direction transverse to every wall. Previously strict signs stay fixed, while tied signs become opposite, so the original score is the average of the two new scores. At least one is as good. With no remaining walls the answer is $n$.

Choose an integer $k$ for which $(1,k,k^2)$ is transverse to every wall. Each vector excludes at most two values. An open region of strict signs contains a point with $w_z-k^2w_x\ne0$. Scaling this point to make the expression equal to one may reverse every sign. Thus one can maximize the **absolute** weighted sum of signs in the chart
$$w=(r,t+kr,1+k^2r).$$
Each form now looks like $a_i r+b_i t+c_i$ with $a_i\ne0$. Orient each to have $a_i>0$ and adjust its weight $q_i$ accordingly.

At a generic fixed $t$, moving along $r$ divides the line into intervals. Each touches at least one wall, and every open sign region occurs for some such $t$. On wall $i$, the sign of form $j$ is the sign of
$$(a_i b_j-a_j b_i)t+(a_i c_j-a_j c_i).$$
Sweep $t$ from negative infinity, changing these signs together at each distinct root. Parallel walls give constant signs. Between roots, if the weighted sum excluding wall $i$ is $S$, the two adjacent intervals have sums $S\pm q_i$. Their greatest absolute value is $|S|+|q_i|$. Taking the largest over all walls and intervals and adding $n$ therefore gives the claimed optimum.

For exact sorting, let $D=2\max_i a_i\max_j|b_j|$. Root denominators are at most $D$, so distinct roots differ by at least $1/D^2$ whenever roots exist. Multiplying by a common power of two greater than $D^2$ and taking integer floors preserves both order and equality. With $m$ remaining directions the algorithm takes $O(n+m^2\log(m+1))$ arithmetic operations apart from gcds and $O(m)$ sweep space. The test oracle enumerates ternary signs including ties and checks feasibility by exact Fourier–Motzkin elimination.
