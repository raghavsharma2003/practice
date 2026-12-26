# Does restoring memory help if the earlier answer is independently randomized?

Secondary to FEEDBACK.md, after chain.py, before seeing feedback.py. An actual trajectory uses whatever earlier word the model selected, and this is often a false pet for the color it chose. Changing an earlier word could sway later answers even if restoring access to the table helps for **both** choices of word.

Hold the earlier X fixed to the spliced branch's chosen color. For each forced Y (0 or 1), define T(Y) as the full-vocabulary probability of the original pet assigned to that color. Let G(Y) = restored T(Y) minus spliced T(Y). Compare three gains within each of the 32 histories.

- Actual gain follows the earlier chosen Y.
- Balanced gain is the mean over Y. It answers what happens if the supplied pet is randomized independently of the history.
- Worst-case gain is the minimum over Y. It lower-bounds the mean improvement under any selection of earlier words, even one adapted to each history, provided the two memory conditions receive the same word. It uses only these two pet alternatives.

The effect of selecting the realized words instead of drawing them evenly is the first minus the second. Check the exact per-history identity. For binary Y this difference is (2Y−1)(G(1)−G(0))/2. Also report the same values on two-choice probabilities. A positive worst-case mean with positive 95% lower endpoint would rule out a gain explained entirely by the model's particular choices of Y in this bank. Predict a positive balanced gain in both families. No adjustment for comparing the exploratory diagnostics, no claim of total effects on unforced trajectories. Use the same bootstrap as FEEDBACK.md.
