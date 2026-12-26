# Reproduction

From a clean checkout of the recorded revision in STATE.md, use Python 3.12 on x86-64 Linux. Work from consciousness-research/lab/source. The same environment also runs the experiment in ../boundary. The original host had four CPUs and 32 GiB RAM. Allow disk space for the checkpoints, scratch logits and a separate environment. No AWS access is needed. Set PAIRS to the checkpoint directory if not using /workspace/pairs. Only model downloads require network access in the run script.

```bash
python3.12 -m venv /tmp/reproduction
source /tmp/reproduction/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r ../boundary/requirements.txt
export PAIRS=/tmp/modelpairs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python test_score.py
bash rerun.sh /tmp/assignment-scratch /tmp/assignment-output
```

rerun.sh verifies pinned weights and regenerates both families, the scalar audit, and independent sequential decoding on three suffixes of the first episode. It requires fresh scratch model subdirectories. To inspect differences against an archived output use `python ../boundary/compare.py outputs/g.triangle.json /tmp/assignment-output/g.triangle.json`, then repeat with q. Floating-point differences are possible across hardware or libraries. Discrepant winners or gates are material. The per-query numbers in the JSON always use recipient label order, including the donor's position probes. Only the donor summary changes the ordinal reference. Raw and conditional probabilities are distinct. See LOCK.md, SELECT.md and REVIEW.md before interpreting any score.

For the original rank protocol, from ../boundary in the same environment use `bash run.sh /tmp/rank-scratch /tmp/rank-output`. Use clean scratch directories for each invocation. The Gemma and Qwen controls are paired within speaker. The separate triangle experiment pairs at the episode level. Timing numbers in exploratory console traces are not reproduction targets.

## Inspect saved answers

Run `python inspect_episode.py g 0` or `python inspect_episode.py q 0` from source/ for the first episode without downloading checkpoints. Only NumPy is required besides the standard library. Replace 0 with any episode through 15. Each stem is a separate read from the same memory. These tables do not represent a conversation. The original and reversed-order prompts agree on associations but have different true answers for position.

After the main run, use the same paths from above to replicate the exploratory analyses.

```bash
python info.py /tmp/assignment-output
python robust.py g /tmp/assignment-output
python robust.py q /tmp/assignment-output
python speakers.py /tmp/assignment-output
mkdir -p /tmp/assignment-columns
python blind.py g /tmp/assignment-output /tmp/assignment-columns
python referee.py /tmp/assignment-columns/g.csv
python blind.py q /tmp/assignment-output /tmp/assignment-columns
python referee.py /tmp/assignment-columns/q.csv
bash secondary.sh /tmp/assignment-scratch /tmp/assignment-output
```

Use a checkout containing secondary.sh for the last command. It loads scratch logits from the locked primary run, verifies the two unsplit timing conditions, generates free continuations, chains three decisions and tests the state components carried by the first two question tokens. To match the archive configuration exactly, see the commands and revisions in ../STATE.md. For the main replication we used an export of 9a1cd04. The later scripts live in subsequent commits on the same branch.

For secondary.sh use revision 47ce336 or later. After it finishes the following commands use the same paths. Run on 48044f3 or later, with the environment variables from secondary.sh set when invoking the model scripts. The post hoc coupling test also works directly on archived primary probabilities.

```bash
python coupling.py /tmp/assignment-output
python feedback.py g /tmp/assignment-output
python feedback.py q /tmp/assignment-output
python carrier.py q /tmp/assignment-output split
```

For the secondary truth check run `python truth.py outputs g q` from a revision including truth.py. In each vector, the first entry is the count or change in count across 32 paths, followed by the mean or mean change and paired episode percentile interval. Correctness about X is determined by the original records, regardless of whether the earlier color assignment to a particular person was correct.

Use `python roles.py g verify` and repeat for q to check the tokenization without running inference. Then use `python roles.py g /tmp/assignment-output` and repeat for q to run the speaker exchange in ROLES.md. This needs only the pinned checkpoints. Each episode records the two original prefixes, the full received prompt under each assignment, the probe text and both answer options ordered true first.

After feedback.py, run `python balance.py /tmp/assignment-output g q` and `python truth.py /tmp/assignment-output g q`. In balance.py, the two supplied pet words are crossed with the two prefix conditions, keeping X fixed. BALANCE.md specifies both the randomized comparison and its worst-case version.

After feedback.py, run `python feedback.py g /tmp/assignment-output other` and repeat for q. This mode in feedback.py regenerates and checks the original data, then other.py analyzes the four cells in OTHER.md.

## One-recording experiment

Use fresh scratch and the same environment variables as secondary.sh. The two original development orders can be inspected via `OMP_NUM_THREADS=1 python period.py g outputs` followed by `OMP_NUM_THREADS=1 python period.py g outputs brief`, then repeat for q. For PARITY.md use the revision in STATE.md.

```bash
python test_parity.py
mkdir -p /tmp/time-output
for m in g q; do
    python parity.py "$m" /tmp/time-scratch /tmp/time-output screen
    if python -c 'import sys,json; sys.exit(not json.load(open(sys.argv[1]))["summary"]["eligible"])' "/tmp/time-output/$m.parity-screen.json"; then
        python parity.py "$m" /tmp/time-scratch /tmp/time-output full
    fi
done
```

The full run is conditional on all screen gates in that family. Recompute saved summaries with `python parity_score.py g /tmp/time-scratch /tmp/time-output screen` or replace g with q and screen with full when applicable. The four cells are in the order 00, 10, 01, 11 for both probabilities and ranks.

Post hoc, on the saved scratch logits of the original two-recording study, run `python rays.py g /tmp/assignment-scratch /tmp/assignment-output` and repeat for q. See RAYS.md. The three elements of each row are the lower and upper numerical estimates of the optimal target probability, then the scale or endpoint.

After rays.py run `python check_rays.py g /tmp/assignment-scratch /tmp/assignment-output` and repeat for q to verify the actual subtraction residuals and both sides of the probability envelope.

Run `python inspect_feedback.py q 0 self` for the first controlled word example. Replace the model by g and the subject by other as desired. The unrestricted top word and probability on each pet are shown for the same eight branches. Inspect the table against the original assignments at the top.

After the screen run, use `python onestep.py g /tmp/time-output /tmp/step-scratch` and repeat for q for the secondary check in BOUNDARY.md. This loads the two-token screen from the same output directory. The first and last corners are checked against the original output. All four conditions in each list follow the same order.
