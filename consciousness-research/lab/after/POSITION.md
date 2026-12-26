# Position versus assignment

Exploratory after the sign test. The numerical referee identified that Gemma's change in probability was almost entirely on queries about the second country. The following algebra explains why that matters. The four observations at a fixed country and query are indexed by c = +1 if the target country is listed last (else −1) and l = +1 if the other city is listed last (else −1). They form the complete product. Swapping the assignment means c l = +1. Let z be log odds of the other city against the true city. The identity

    z = a + b c + d l + h c l

has four coefficients equal to the respective means of z, z c, z l and z c l. The conditional swap effects when asking about the first versus last country are 2(h−d) and 2(h+d). Thus half the difference of those effects, 2d, is the **city position** effect, unrelated algebraically to 2h, the mean effect of changing which country the city accompanies. The identity is exact and saturated. It is not a process model. Log odds avoid saturation and third-token mass but not scale changes. A large movement of a can alter a probability-scale interaction even if h does not change.

In the already scored data the high-minus-low city-position contrast changes by −4.738 log odds for G and +2.308 for Q. In contrast the assignment change is −0.940 and +3.294. The first interval for assignment includes zero. Some Q random-eighth controls move position still more. No massaging of the original threshold. A result on position is not a result about binding.

**Before scope inference.** Predict a negative city-position change in Gemma 3 4B IT and positive in Qwen3.5-4B when "Report" is changed to "Notes" and when "conference venue" changes to "film location". Look for absolute change ≥1 log unit and a paired interval excluding zero in each, purely as a wording sensitivity check. Also measure the same contrast during the split interventions, on smaller instruction checkpoints and paired base checkpoints. These use the same country pairs and cannot be an independent confirmation.
