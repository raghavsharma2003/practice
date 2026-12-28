# Local review feasibility test

[Decision rules](LOCK.md) were committed at 05b1e47 before collecting any answers. Rebuild the two banks and check the scorer without loading weights, from this directory with Python 3.12.

    python bank.py
    python test_score.py

The frozen facts in records.json are a filtered projection of [GeoNames countryInfo](https://download.geonames.org/export/dump/countryInfo.txt), © GeoNames contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and the [NIH PubChem periodic table](https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/JSON). The country list excludes small populations, a legacy record, and a set of territories and potentially ambiguous capitals. The other lookup uses element names and atomic numbers. The raw files change. Pass a directory holding the original countries.tsv and elements.json to bank.py to regenerate the frozen files from the matching source hashes. SQL questions use generated integer data and two independent answer computations.

For a local CPU reproduction install torch 2.8.0 CPU, transformers 5.27.1, tokenizers 0.23.3, numpy 2.2.6, sentencepiece 0.2.3, safetensors 0.8.0 and gguf 0.19.0. Set PAIRS to a folder containing the [pinned g1 checkpoint](../../../boundary/download.py). From this directory run

    export PYTHONPATH="../..:${PYTHONPATH:-}"
    export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
    export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
    python collect.py preflight
    python collect.py /tmp/triage-answers.jsonl
    python score.py /tmp/triage-answers.jsonl

The first line records model, token, question and packed-weight fingerprints. Remaining lines have four answer logits in A–D order per arm. The collector writes the whole file only after all arms finish. Scores are in counts except headroom_per_100. A STOP rules out collecting any review requests. The comparison uses reference arithmetic on the unpacked weights. Different CPU kernels can change close calls.

## Closed at the first stage

**STOP.** The required factual degradation did not occur. No request scores were collected. In this directory replay the saved first stage with the standard library, then cross-check all six comparisons via NumPy.

    python score.py answers.jsonl | cmp - decision.json
    python check_table.py answers.jsonl decision.json

Inputs, collector and rules of calculation are frozen at f0688c8. The exact decision is in [decision.json](decision.json). The eligibility flag for each separate row only describes how that row compares with the three thresholds. Only facts paired with Q4_0 can authorize the second stage.

| Bank, 128 pairs each | Change | Clean correct | Changed correct | Newly wrong | Newly right | Both wrong | Maximum extra corrections per 100 over best fixed rule |
|---|---|---:|---:|---:|---:|---:|---:|
| Facts | Q4_0 | 83 | 88 | 7 | 12 | 33 | 7.03 |
| Facts | Sparse | 83 | 80 | 10 | 7 | 38 | 5.47 |
| Facts | Sign | 83 | 75 | 15 | 7 | 38 | 5.47 |
| SQL | Q4_0 | 40 | 33 | 22 | 15 | 73 | 11.72 |
| SQL | Sparse | 40 | 33 | 31 | 24 | 64 | 18.75 |
| SQL | Sign | 40 | 30 | 30 | 20 | 68 | 15.62 |

On facts the Q4_0 pair disagreed on correctness 19 times. A perfect router could correct 52 errors. Each fixed confidence rule corrected 43. The best hindsight rule for the ten-band interface corrected 45.5 in expectation. Those differences leave room in principle. The failed condition was the direction of the accuracy change. Neither this sample nor the controls establish that quantization generally improves recall or that models can recognize their impending errors.
