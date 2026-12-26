# How could an apparent reduction in spillover be spurious?

**OPEN — additional falsifiers for the question at 5f03744.** Written during development, before any large model outputs were fetched. Preserve the gates of LEARNING.md even if a stronger interpretation fails. An independent reviewer was given the design and implementation without results.

### One average can conceal a worse partner effect

Take a toy response with only two possible tokens, probabilities (1+T)/2 and (1−T)/2. For all three roles let an ordinary learner and the two controls give T = .35(x+y), where x and y are the labels ±1. Ties use the same fixed token. Replace the response functions with

    first    .35(x+y) + .001(x−y)
    partner  .40(x+y) − .001(x−y)
    new      0

Both diagonal effects increase, all four conflict answers become correct even though |T| is only .002, and average leak falls from .35 to .1995. **Partner leakage worsens from .35 to .399.** This is an algebraic counterexample. Report separate paired intervals for both off-diagonal cells and both conflict margins. Require a positive lower bound for the actual partner benefit versus each comparator before asserting better separation. Measure per-role menu mass and normalized preferences.

### Four corners separate two sources of leakage

For one recipient and one item, write T(x,y) = b + u x + v y + w xy. This is an identity on the four assignments. The two conditional influences are u+w and u−w. Thus

    mean_y |S(y)| = (|u+w| + |u−w|)/2 = max(|u|, |w|).

The last equality follows by taking the sign of the larger term. The diagonal and opposite contrasts (T++ − T−−)/2 and (T+− − T−+)/2 are u+v and u−v. For the partner, improving accuracy on conflict can reduce |u|. Damaging agreement alone can also do it. Separate the signed main effect, its absolute value, excess due to interaction, and both agreement and conflict. See python breakdown.py outputs/learning.

For the ordinary one-step learner, label sign s and gap g give the exact scalar derivative s sigmoid(−s g) = (s − tanh(g/2))/2. Fixed teaching inputs therefore imply a raw update B + x A + y D. Every input transformation independent of assignments with that same derivative preserves this identity. When each world is calibrated at its own step size, the x half-difference in the **applied weights** at fixed y becomes

    mean(α₊,α₋) A + (α₊−α₋)(B+yD)/2.

The second term can move a partner's answer even if first-person gradients cannot. Include an additional run using one raw scalar shared by all four worlds per lesson and rule. Using one Frobenius norm would still rescale the raw updates. Record audit drift and scale ratios. With a common scalar, any nonzero w in output space reflects nonlinearity or numerical error for this class of learners.

### What the controls must preserve

* A sham giving x to the first person and y to **every** name has perfect primary scores. P_new and a trained-versus-untaught name contrast are necessary before claiming name binding. Counterbalance names and test a version where both participants are named before claiming a special first-person effect.
* One unordered list of words per role can give correct answers when each word appears in only one menu. Include paired topics with the very same two options and reversed assignments, keeping the word inventory within each role exactly equal across worlds. Test open responses too. Accuracy on unique menus alone supports only role-conditioned choice.
* Use shared randomness over the quartet. Label-independent fixed noise alone has zero source effect. Fresh independent noise in each world inflates absolute leakage. Compare to supervised updates with random alterations, matching site, calibration opportunity and dose.
* Control the neutral audit separately. Test outcomes over a dose curve and a frozen step, then compare estimates at overlapping doses. A match on a few calibration positions is weak evidence.
* Require complete manifests, paired examples and tests of the production four-copy batching before confirmation.

### Leave the trained name out at scoring

At the revision adding name_check.py, run python name_check.py outputs/competition on the c931de1 development outputs. No prompts are synthesized. All three names/roles were evaluated before this attack. Replace both trained partner answers on each conflict pair with the two corresponding answers for the uninvolved name. Require correct **partner** choices both times, and keep both first-person choices correct. The untouched role never received teaching labels. This test uses two menu orders per topic as dependent observations. Counting successes here does not supply an inferential sample size.

For a graded diagnostic, subtract each name's own mean T across the four worlds for the same item and order. Use the untouched person's centered changes to predict the trained partner's changes with no fitted parameters. Divide summed squared residuals by the summed squared changes of the trained partner. This statistic only describes the changes with world, without fitting a baseline name preference. It cannot show that the neural representations are the same. Name exchangeability at output is strong evidence against interpreting the conflict switch count alone as identification of individuals.

### Direction of transfer to a third person

This diagnostic follows inspection of P_new and the primary results. It uses the original held data again. From after/ run python outsider.py outputs/confirm LOCK.json. For the untaught person, unsigned first-person influence and unsigned partner influence can change in opposite directions. To detect a preference regardless of which word was assigned to whom, calculate (T−+ − T+−)/2. It is exactly the signed partner main effect minus the signed first-person main effect. Positive values favor the partner. The winner analogue counts how often the third person's highest-probability token follows the partner in both conflicting worlds at a given topic and order. An untaught person has no correct label. These are descriptive rates, not accuracy.

All resampling is paired at lesson level. The pointwise intervals in outsider.csv do not adjust for post hoc selection. The arithmetic identity is checked on every example. Neither a name match nor a transfer rate establishes a representation of a persistent individual. The directory challenge varies which person the same alias denotes.
