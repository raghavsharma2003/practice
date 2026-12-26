# Can poor dose matching explain the apparent lead?

**OPEN — Per-prompt comparison, stronger attack.** The late pulse strongly affects self stories but is harder to reproduce with equal output disturbance on exactly those prompts. The problem is large enough to flip an interpretation. A pooled match can concentrate damage in a different speaker, and dropping unmatched cases could exclude the most disrupted examples. Keep the original PHYSICAL.md Gemma and late MOVING.md Qwen pulses and all earlier selected opening pairs. This test uses development questions only. It does not pick the transfer strength.

## Before running

Under exactly the frozen interventions above, use three original draws 19501–19503 and three new ones 71321–71323 for each of sign, local Gaussian, rotation and random eighth, plus reversal. Compare within every row on the same eight clean positions, using the fixed search in ROWDOSE.md including ceiling .9 and ten midpoint evaluations. Leave all readouts unchanged. Retain every measured answer and all misses. Use two new masked readings in the original ADHU format, identical within-study texts rated only once. Check old and new raw clean and full trajectories for equality separately from reader agreement. Require original ability gates for ordinary and transplanted speaker tests. Only the former branch shares the exact story prefill. The latter repeats the identical rule on the counterfactual prefill after a single hidden cue replacement. No probe uses the generated story.

Use BRANCHES.md joint history with all six answers. Expect ≥.30 histories, ≥.25 joint for each full pulse. Expect logit disturbance to explain some of the gain. Require ≤5% mean discrepancy and ≥90% of cases within 20% both for the self rows alone and for both speakers combined on every sign and Gaussian draw. Report named doses separately. Predict at least one loss of the .10 margin to a comparison draw, and explicitly test it. Keep rotation and random eighth separate.

## Bound

Write x for binary full joint success and y for control success. Keep y if the ratio of mean eight-position KL to full on this exact self row is in [0.8,1.2]. Otherwise assign y either zero or one. The smallest possible mean of x minus the completed y gives every missed comparison a success. The largest gives it a failure. These endpoints are attainable over unrestricted binary completions. They make no smoothness assumption and keep the measured pulse fixed. They cannot remove confounding within tolerance, support matching of free paths or establish that a missing dose actually exists. Report also tolerances .10 and .05, no selection.

Require a worst-case advantage ≥.10 over every sign and Gaussian draw with strictly positive paired lower limits at .025/24 across two architectures, two primary control groups and six draws. Use the same 24-topic bootstrap resampling within writer as PHYSICAL.md and condition on these particular seeds. This is a development challenge. Even a pass cannot override the separate report and rank failures.

## Commands

From acute/ run python envelope.py H and R for tokenizer checks and python envelope_stats.py test for complete enumeration of 4,096 binary fixtures with four rows. Small-model smoke with mkdir -p /tmp/envelopetest then python envelope.py g /tmp/envelopetest and python envelope_stats.py g /tmp/envelopetest. For GPU collection use STUDY_MODEL=H bash remote.sh and R. Preserve environment and gzip -n under outputs/envelope. Use python envelope_stats.py H export /tmp/envelopeH, then python envelope_stats.py H score using review/envelope/H, likewise R. Two tagged GPU workers at up to $6 per job, same 85 minute timeout and automatic shutdown. Cumulative provision $217.60 including prior outstanding jobs.
