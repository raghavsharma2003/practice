# Blind FAR referee report

I found no counterexample to the exact adverse covariance rule, point certificate or failure-count thresholds for the specified inputs. One conditional issue concerns the ordinary percentile gate if its external correlation routine can return NaN.

I read only the original design in `/tmp/FAR_original.md` and the project source `far_stats.py`. I used synthetic arrays exclusively. To preserve blinding I compiled the selected functions from that source without importing project dependencies. My centered Pearson routine stands in for the external correlation routine. The test does not inspect the real forecasts, labels, writer assignments, draws, bootstrap helper, external correlation code or results.

From `acute/` run `OPENBLAS_NUM_THREADS=1 python -B review/far/blind.py`. The run passed.

## Attempts to falsify the result

- I rebuilt counts for all 32 resolutions of five live disputed displays, including duplicate occurrences and opposite roles. An unused dispute was excluded. The increments reconstructed every count exactly.
- For 106 individual synthetic draws I compared the adverse failure indicator with direct enumeration using exact rational numbers and repeated sampled observations. All agreed, individually and in batches. The cases include writer-stratified resampling, predictors one representable step apart, signed carries between 32-bit pieces, cancellation across the binary64 exponent range, numbers on either side of the exact decimal 1e−10 cutoff, two draws requiring opposite choices of the same bit, and a denominator made zero only by a disputed resolution.
- Across 104 point resolutions with nonconstant predictors, I evaluated the original tangent and chord expression at each assignment, obtaining the coordinate bounds directly from all assignments. Its minimum and decision agreed with the code. Every expression was a lower bound on the true squared-margin statistic. Three adjacent floating inputs straddling the 1e−8 boundary gave fail, pass, pass. A negative contrast and flat predictors failed. A uniform shift by three counts left every correlation at one but failed the certificate, demonstrating the planned conservatism.
- In separate 100,000-draw panels with positive ordinary percentiles and a passing point certificate, the mask and joint adverse counts (624, 624) passed. Both (625, 624) and (624, 625) failed. Either negative ordinary lower endpoint blocked the result.

## Conditional ordinary gate issue

If the external Pearson routine returns NaN for a constant sample, a single constant joint draw can yield `joint_lower4=NaN` while `ordinary` and `robust` are both true. This occurred with my Pearson routine when one stratified topic draw omitted the only informative topic and the other 99,999 draws retained it. Python's `min(positive, NaN)` retains the first argument. The exact joint adverse count correctly equaled one. This example does not undermine the exact adverse bound. Its relevance to the actual gate depends on the external convention for constant draws. Check that convention and both lower endpoints independently. An explicit comparison of each endpoint with zero and a finiteness check would prevent a missing value from passing.

The local code checks total topic weight 48 but relies on external sampling for the three separate writer totals of 16. Those totals can be independently checked on the actual weight matrix. I did not test the generator or any project data.
