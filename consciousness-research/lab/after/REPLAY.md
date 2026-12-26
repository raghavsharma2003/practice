# GPU verification

Run from consciousness-research/lab/after in a full clone of the research branch. A git archive of the **specific code under test** is expanded into a new directory for each invocation. The GPU workflow uses Python 3.12, CUDA 12.8 PyTorch, Transformers 5.27.1 and a 48 GB L40S. Use Linux with a compatible driver, 64 GB host memory and around 100 GB free per workspace. Allow public model and Python-package downloads. Weight blobs are verified against the pinned metadata. No credentials, SSH or cloud API are required by the scripts. See weights.py and ../boundary/download.py for the checkpoints. Check the applicable model terms.

```bash
bash reproduce_after.sh sign /tmp/sign-clean
bash reproduce_after.sh scope /tmp/scope-clean
bash reproduce_after.sh owner /tmp/owner-clean
```

The new directory must not already exist. The results are under its results/ subdirectory. To repeat the pilots, replace the first argument with reversal, ordinary or binding. In a clean run, do not point PAIRS at a previous download. The historical remote.sh in each revision expects an empty disposable GPU machine with write access to /opt. The wrapper changes just the hard-coded output path of the small launcher and installs sequentially. Original model code and stimuli remain those of the git archive.

For each recorded file compare numeric and categorical content with `python ../boundary/compare.py ARCHIVED.json RECREATED.json`. This script rejects changed categorical fields, winners and schema. It reports numeric differences, it does not automatically declare a tolerance acceptable. Check for different gates and compare raw files even when aggregate statistics agree. For the sign test the raw files end in .held.sign.json and the summaries in .held.stats.json. For the learning test the suffixes are .lessons.json and .owner.json. The scope outputs end in .scope.json. Use the commit-specific analysis, as later versions may have additional diagnostics.

The two families are always required. A per-model pass in a printed summary is insufficient. Use `python both.py DIRECTORY/{G,Q}.held.stats.json` or `python both.py DIRECTORY/{G,Q}.owner.json` in Bash. See SIGN.md, OWNERSHIP.md and the recorded exceptions in ../STATE.md before interpreting a passing number.
