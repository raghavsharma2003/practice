# Acute temporal mixing

[Question](PLAN.md) · [Development](CHALLENGE.md) · [Held bank](INTERVIEW.md) · [Lock](SPEC.json) · [Decision rules](COLLECT.md) · [Attacks](CHECKS.md) · [State](../STATE.md)

The earlier [supervised study](../after/) showed how a learned choice could follow an answer prefix. Here the question is whether slowing a single kind of update inside a frozen chat network changes the relative influence of its prior about itself. Pretrained checkpoints are external references. No supervised update, example lookup or stored steering direction is used at inference.

[Held result, controls and independent reviews](PLAIN.md). The preregistered rule failed both families. Both independent reruns matched byte for byte. See [the next development test](TIMING.md) for the same question at the two branches of the gated MLP.

## Reproduce the archives

Start in this directory. Python 3.12 and NumPy 2.2.6 suffice for the result tables. Keep Python assertions on. For each model pass H or R as the last argument to limit a command to one family.

```bash
python describe.py outputs
python review_challenge.py outputs
python analyze.py outputs/primary SPEC.json
python sensitivity.py outputs/primary SPEC.json
python deletion.py outputs/primary SPEC.json
python verify.py
```

For read-only verification of confirmation run only the final command. It checks every saved row and topic against the frozen bank and every per-row dose, checks the 32 leading IDs and their base weights, re-sums the archived affinity, probability and KL blocks, recomputes paired intervals and deletion bounds and compares against the clean independent rollout. It cannot check tokens omitted from the top list against the winners without regenerating the full model predictions. A reproducible failure of a scientific threshold can pass all data checks.

## Use fresh weights

For the initial screen, matched challenge and paired confirmation the exact run revisions are ac23f9a, 9c41342 and a0b0b16, respectively. Always use the corresponding archive. The following example is for a clean confirmation in a temporary folder on a CUDA machine. The actual runs used separate 48 GB L40S instances.

```bash
set -euo pipefail
work=$(mktemp -d)
git -C "$(git rev-parse --show-toplevel)" archive a0b0b16 consciousness-research/lab | tar -x -C "$work"
cd "$work/consciousness-research/lab/acute"
python3.12 -m venv "$work/env"
source "$work/env/bin/activate"
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
grep -v '^torch==' ../boundary/requirements.txt >"$work/pinned.txt"
python -m pip install -r "$work/pinned.txt"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PAIRS="$work/models"
mkdir -p "$PAIRS" "$work/results"
for m in H R; do
  python ../after/weights.py "${m}1" "${m}0"
  python held.py "$m" "$work/results" SPEC.json
  gzip -n "$work/results/$m.held.txt"
done
python analyze.py "$work/results" SPEC.json
```

The weight downloader makes explicit network requests and checks digests at pinned revisions. Gemma artifacts use the mirror and match upstream weight digests. Do not rely on byte identity across different hardware or numerical backends. The recorded identical-machine rerun tests repeatability on this software stack, not independence of prompt samples.

For local integrity tests, use python test_acute.py and python deletion.py. With the tokenizers available, use python verify_source.py, python interviews.py and python test_pipeline.py R. The last uses entirely synthetic predictions, tests that the statistical procedure rejects them, and discards them.
