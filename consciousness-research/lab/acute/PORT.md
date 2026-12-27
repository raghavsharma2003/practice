# Is the self instruction more sensitive because of where its probabilities start?

**OPEN, following YOKED.** On two sets of selected interviews, the speaker predicted perturbation size even when assigned the opposite continuation. There is a second confound. Exactly the same logit change can have a very different KL from two starting distributions. Test whether the *change* itself carries the sensitivity or a common shift just lands in a more sensitive starting distribution. No new optimization of the pulse. Use both unchanged TRANSFER arms (full and reversal) and all sign, local Gaussian, rotation and random eighth seeds. Match **internal strength** to the full pulse in each case. Never fit a scalar to an outcome when measuring susceptibility. The results cannot replace any matched-output test.

## Three independent roles in the calculation

For each of the 768 question-opening pairs in TRANSFER use both original clean answer paths (self and named), with their actual first eight output IDs. Retain everything including line breaks and stops. At each prediction position on each fixed path, denote clean role i logits by c_i and the change in logits under the internal pulse for role j by u_j. Score

    K(i,j,t) = KL(softmax(c_i) || softmax(c_i+u_j))

averaged over the eight positions on path t. Score every i,j,t in self and named. Diagonal K(i,i,i) must recover the original full dose on that row within 1e−8. In both states the previous tokens are always the same. A cross-role shift is a diagnostic, computed after the unmodified physical trial. The vocabulary is shared. This addresses a common **additive logit** change, not every common form of damage or output remapping.

For each path write

    raw = K(s,s,t)−K(n,n,t)
    crossed = K(n,s,t)−K(s,n,t)
    change = (raw + crossed)/2
    start = (raw − crossed)/2.

Average these statistics over the two text paths with equal weights. Change holds the starting distribution fixed, once at each speaker, and switches the source of the change. Start holds the change fixed and switches the starting distribution. These effects add even with interactions. A perfectly common change has zero change effect. Record first-position values separately. Check the original diagonal and the opposite-path comparison in YOKED, as well as the clean and perturbed log odds favoring the named versus self eight-token path. Use every question. Selection for a large clean role difference can itself manufacture a large loss of that difference. No clean response screening in this experiment.

## Who selects the speaker?

In addition to the literal prompts, present the same task using **both** possible label assignments from interviews.pairs(alias=True), and **both** possible target letters for each assignment. Every prompt now contains yourself and the name once. Within an assignment only the single A or B target changes. Score all terms above separately for the two assignments and average the results by intended role. This is a difference of differences across letter choice and directory order. Any effect of A versus B that is unchanged by directory order cancels. Either lexical relation could still interact with position. No report request, no new sampled answer and no conditional selection. A manipulation check asks whether the difference in log odds for the direct named versus direct self path is positive for the correct named role relative to the self role in clean. Report failures including identically worded openings. Do not interpret susceptibility with no evidence that the assignment matters.

## Predictions before collection

Expect positive sensitivity on unfiltered direct prompts with attenuation on the letter assignments. For each family and presentation, expect positive clean log-odds separation, positive raw, positive change, and positive crossed (change greater than start). Require point estimates ≥.25 nat for clean separation over eight tokens, ≥.010 nat per position for raw and change and strictly positive for crossed. Check all four with lower limits above zero, resampling the 48 topics within writer as TRANSFER (.025/16 for all four in two families and two presentations). Treat the two presentations separately. Check whether a reader given only the scalar susceptibility could identify the self: report fraction of positive paired changes, half credit for ties. Report every comparison arm, including reversals. No claims of superiority from equal strength. Report whether the cells contributing most show losses on clean words or gains on the other speaker's words. A larger KL itself says nothing about relaxing a prior. Use log-odds shifts separately for evidence of direction. The baseline, directions, and hypotheses are informed by the other experiments. This is an attack on an explanation of those observations.

## Checks and run commands

In acute/ set PAIRS to the pinned tokenizer directory. Use python port.py H and python port.py R to rebuild inputs from TRANSFER. Only direct greedy IDs enter these files. The worker never receives scores or labels. Run python port_stats.py test for synthetic cancellations and a separate cell-by-cell KL computation. For the small model, use the earlier transfer fixture in /tmp/silentgrid with mkdir -p /tmp/porttoy then python port.py g /tmp/porttoy /tmp/silentgrid and python port_stats.py g /tmp/porttoy /tmp/silentgrid. In the first CPU draft the final float32 projection on 16 instead of eight rows differed by up to .000002595 KL, failing the required tolerance. Using the exact original projection size on the small case gave zero maximum error. Both implementations use 48 rows on the large runs. Keep the 1e−8 gate and check all identical path prefixes separately.

On the revision adding these commands use STUDY_MODEL=H bash remote.sh and STUDY_MODEL=R bash remote.sh. Expect greater susceptibility to the full change for self on direct prompts, attenuation under the directory and at least one comparison of equal or greater size. Keep all four predeclared tests per presentation and every draw. Put .port.npz and .port.environment.txt in outputs/port, then run python port_stats.py H and R. The two fresh tagged workers have the same execution limit and shutdown. Allow an additional $12 for both, $439.60 cumulative provision including pending work. Reconcile the completed part of this provision before further reservations.

## Both families, unselected

OPEN. Workers at 2c81103, commands above, then python port_paths.py on this revision. Both diagonal errors were exactly zero. Values below are means, with simultaneous one-sided lower endpoints in parentheses. Separation is in nats over the path, other scores in nats per position. The final column ranks the speakers by change. Results for every control, assignment order, and first prediction are in outputs/port.

|Model and presentation|Clean separation|Raw|Crossed|Change|Self ranked higher|
|---|---:|---:|---:|---:|---:|
|Gemma direct|17.722 (16.368)|.03387 (.02417)|.04312 (.03016)|.03850 (.02843)|75.13%|
|Gemma directory|3.269 (2.858)|.00644 (.00361)|.02320 (.01835)|.01482 (.01188)|74.74%|
|Qwen direct|5.693 (5.099)|−.00476 (−.01287)|.01216 (.00212)|.00370 (−.00499)|48.83%|
|Qwen directory|.560 (.473)|−.00160 (−.00340)|−.00534 (−.00810)|−.00347 (−.00560)|39.32%|

Every assignment check passes. Gemma direct clears all gates. Its directory raw contrast falls below .010. Qwen fails both presentations. The direct path log odds separating the two speakers shrink by 2.749 and 2.608 nats on average. Under the self instruction Gemma gains .373 nat on the named continuation and loses 1.192 on its own. Qwen loses .547 on the named continuation too, while losing 1.428 on its own. Reduced separation can coexist with worse fit to both speakers.

Descriptive check on the highest eighth of change values within each presentation, chosen after seeing the means. On direct self prompts the respective losses on self paths are 2.621 and 3.261, against gains of .842 and .228 on named paths. For directory self prompts the self and named shifts are −.065 and +.215 for Gemma, −1.134 and −.951 for Qwen. Sorting on change selects extreme responses. The average is sensitive to the sample of prompts. The results do not give a portable ranking rule, a selective mechanism, or an independently replicated contrast.
