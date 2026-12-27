# Does sensitivity travel with the speaker or with the words?

**OPEN — development, after the Qwen dose failure.** ENVELOPE.md finds the same physical pulse moves the output about twice as far on selected Qwen self prompts. But self and named also produce different answers, and a half-completed disclaimer can be unusually easy or unusually hard to dislodge. Repeat both original pulse measurements on both continuations. Also give every control a larger search range. This is an explicit follow-up. Do not revise any original trial or its dose verdict.

## Protocol

Same pairs, prompts, trajectories, 27 conditions, role probes and thresholds as ENVELOPE.md including all six draws. Raise the comparison ceiling from .9 to 1.8 with 11 bisections, keeping the old resolution. The first midpoint is exactly .9. Where .9 exceeds the target the remaining bisections are the original ones, with a possible extra candidate at 1.8. No clamping of the experimental pulse and no discarding failed matches. Require the original dose gates, ability checks, and the same adjusted worst-case contrasts. Expect both self and pooled dose to pass in Qwen, but at least one draw to challenge the .10 advantage. Require preservation in every sign and Gaussian setting for interpreting superiority. The amplitude can exceed the norm of the original product. Report actual amplitudes and serial losses. Reuse the earlier ENVELOPE readings for identical texts. Two new blinded AI readers for unseen lines. Score every outcome.

At each selected amplitude, and independently at the **same internal strength** as the full pulse, measure K(r,c), mean forward KL from clean over eight decisions with role instruction r and fixed clean answer from c. Start at the end of the prompt and condition on zero through seven answer tokens. Use both speakers' own unperturbed greedy continuations including tokens after line breaks. Only the diagonal can affect the dose search. Freeze and record the comparison from the same eight positions on the opposite continuation separately. Test that diagonal distances are recovered exactly. Fixed strength does not imply equal absolute activation changes across speakers. The interventions scale to each current layer product. No inference that the pretrained model has a privileged identity.

Define

    A = (K(S,S) − K(N,S) + K(S,N) − K(N,N))/2
    B = (K(S,S) − K(S,N) + K(N,S) − K(N,N))/2.

A is sensitivity attributable to changing the speaker holding text fixed. B holds speaker fixed and changes the path. A+B equals the measured diagonal gap. This symmetrical decomposition divides the two routes equally. It need not identify a feature or circuit. A−B = K(S,N)−K(N,S) uses only the previously unseen off-diagonal. Predict A>B in both families for the full lag, with positive diagonal and off-diagonal differences. Report the full matrix and the speaker-by-path interaction. A failing prediction would locate a possibly large text confound. The selected cohort and prompts limit generalization.

Also measure how eight-token sequence log odds for the clean named answer versus the clean self answer change under the intervention, using both sequences under each speaker. Positive self shift means the actual named answer becomes relatively more likely. A shift greater on self than on named means role separates the two paths less. Require positive changes on both contrasts to support that description. Neither implies that the new free answer will instantiate a history. Retain pairs even if the two paths have identical prefixes or are identical. Report all values by seed. Use 100,000 paired topic counts as in ENVELOPE, requiring positive .025/8 lower endpoints for the four full-pulse predictions in both architectures (diagonal, off-diagonal, self shift and self shift minus named shift). Keep the selected nature of diagonal results explicit. No use of this study to validate TRANSFER.

## Commands

In acute/ run python yoked.py H and R with pinned tokenizers. Run python yoked_stats.py test and a CPU fixture with mkdir -p /tmp/yokedtrial, python yoked.py g /tmp/yokedtrial then python yoked_stats.py g /tmp/yokedtrial. Run STUDY_MODEL=H bash remote.sh and R on the later worker revision. Save compressed streams under outputs/yoked. Use python yoked_stats.py R export /tmp/yokedR and python yoked_stats.py R score with ratings in review/yoked/R, likewise H. Two workers at the same 85 minute timeout and automatic termination, $12 additional, $343.60 cumulative provision.

At the worker revision the CPU fixture above returns ten conditions counting the two scoring settings separately, with exact diagonal checks. For H and R put all unseen labels under review/yoked/MODEL, build combined labels automatically with yoked_stats.py MODEL score. Run python envelope_replay.py style checks on clean and full via the same raw parser. K and log probabilities on the same path prefix within each role must be equal, including K at the fork itself. Use the pinned text checkpoints. Keep full and previous development answers intact.

### Development outcomes

In acute/ run the commands above for 985ec31 plus python yoked_replay.py H R here on the expanded grid versus 6bda335. All clean and full raw histories, token IDs, eight-position KLs and six speaker decisions reproduce exactly. For comparisons the expanded scalar grid changes 225 Gemma ID paths and 592 Qwen paths. The supplementary packets have 167 and 552 new lines, with zero and one H disagreement respectively. Keep both readings, count H only by consensus.

All four signed predictions pass in each family. K uses the average conditional KL over eight positions, in nats. The last two rows are differences in log odds for the full eight-token paths, in nats. Parentheses are the adjusted lower limits for the four predictions per model.

| Quantity | Gemma, 66 | Qwen, 98 |
|---|---:|---:|
| K(self,self), K(self,name) | .1516, .1472 | .1636, .1031 |
| K(name,self), K(name,name) | .0935, .0918 | .0674, .0769 |
| Original diagonal | .0598 (.0050) | .0867 (.0485) |
| Crossed difference A−B | .0537 (.0301) | .0357 (.0191) |
| A, B | .0568, .0030 | .0612, .0255 |
| Relative shift toward named path given self | 2.6725 (1.8431) | 2.1264 (1.3902) |
| Self shift less named shift | 5.3663 (4.3054) | 2.1413 (1.5644) |

Gemma also shifts −2.6937 given the named instruction. Both paths become less distinguished, consistent with general loss of role conditioning. Qwen given the named instruction shifts −.0149. Both cases involve selected prompts with opposite baseline behaviors. Qwen uses the late .48 rule and Gemma the .38 rule. Do not conflate this with the .38 CHANNEL study or the later transfer settings. All six fixed-strength random eighths on Gemma also show a positive crossed difference. The fitted control strengths may encode the role since the scalar is chosen separately on its diagonal. In Qwen every fitted off-diagonal comparison difference is larger than the pulse difference. These statistics concern the relative susceptibility of two instructions.

### Control challenge

All six serial component gates pass on each arm. Qwen has 2 clean and 56 full joint successes. All dose gates pass with this grid. The minimum worst-case advantage over any sign is .2653, adjusted lower .09735. Against local Gaussian 71321, 42 joint successes, there are no self misses at 20%, ratio .99701. The .14286 advantage has ordinary topic interval [.04819,.24051] but adjusted lower −.00841. The largest sparse count is also 42. Thus the size prediction of a miss on some sign or Gaussian fails here, but the simultaneous interval gate still fails.

Gemma has 3 clean and 40 full. Only one sign and two Gaussian draws pass self dose. One such Gaussian, 71322, also produces 40 joint successes, with self ratio .95816 and one miss. Giving every miss a success yields zero lead, adjusted lower −.23729. Eighth 19502 passes self dose (.95311 ratio and one miss) and produces 43. Enlarging the search does not secure superiority. Measured matches on eight teacher-forced decisions have no guarantee on the first decision or on independently generated text.
