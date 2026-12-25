# Adversarial prior-art check, T3 and T4 (25 Dec 2026)

Limits: arXiv and transformer-circuits.pub were blocked for fetching, so details come from search summaries or this project's earlier reports. Read the starred (*) papers before claiming anything. Six GitHub repository searches returned nothing.

## T4: REFUTED as worded (because it includes "steering")

Closest prior work:
1. Preventative steering*, https://arxiv.org/abs/2507.21509 : adds a trait vector during fine-tuning, removes it at test. Covers transient activation perturbation; aim is preventing a trait, not revising one. Follow-up https://arxiv.org/html/2508.06249 .
2. CAFT*, https://arxiv.org/abs/2507.16795 : ablates concept directions during fine-tuning, against emergent misalignment (EM). Same coverage; targeted.
3. Latent adversarial training*, https://arxiv.org/abs/2407.15549 : adversarial activation perturbations during fine-tuning remove backdoors (trigger unknown) and harden unlearning. Covers perturbation-assisted revision of rigid behaviour; optimised, not content-free.
4. FT-SAM, https://arxiv.org/abs/2304.11823 : perturbation-based (SAM) fine-tuning removes backdoors better than plain fine-tuning. Weight space, vision.
5. Random Noise Augmentation, https://arxiv.org/abs/2501.19202 : Gaussian representation noise on retain data during LLM unlearning. Content-free, during training; aimed at unlearning robustness.
6. Steering/ablation during EM fine-tuning with random controls: https://arxiv.org/abs/2607.21356 , https://arxiv.org/abs/2607.04510 (sign depends on the data).
7. NEFTune https://arxiv.org/abs/2310.05914 (embedding noise during fine-tuning); NoisyTune (noise before). Regularisers, not revision tests.

Still new (not found): an untargeted gain or attention-flattening change, not derived from the behaviour, applied only during a corrective fine-tune of an already installed behaviour, then removed, compared with dose-matched noise on revision, retention and persistence.

Corrected statement: "To our knowledge, no study has tested whether a behaviour-agnostic, receptor-style gain or attention perturbation, applied only during corrective fine-tuning and then removed, revises an installed LLM behaviour with a better revision/retention trade-off than plain fine-tuning or dose-matched noise."

Confidence: about 65%. Required baselines: LAT, random-direction ablation, NEFTune, SAM. SYNTHESIS.md's "only noise-as-regulariser work" line should be corrected.

## T3: the idea is NOT new; the specific measurement survives

Closest prior work:
1. J-space paper*, https://transformer-circuits.pub/2026/workspace/ : per report 01, its Discussion invokes psychedelic ego dissolution and calls the base model a stable instance of workspace without self; it also compares base and post-trained J-lens. Covers the concept and the readout.
2. Assistant Axis*, https://arxiv.org/abs/2601.10387 : axis exists in base models; base models steered along it; drift off the Assistant measured. No base-distance result under perturbation found.
3. Re-Emergent Misalignment, https://arxiv.org/abs/2507.03662 : projects onto instruct-minus-base direction; fine-tuned models drift toward base in middle/late layers. Covers the metric; perturbation is fine-tuning.
4. Activation stitching, https://arxiv.org/abs/2611.36390 : splicing base activations restores precursor behaviour. Converse manipulation.
5. Crosscoder diffing, https://arxiv.org/abs/2504.02922 : base/chat latent comparison; warns "chat-only" latents can be artefacts.
6. UK AISI `ego_death` steering, https://github.com/UKGovernmentBEIS/llm-self-steering (report 11): no base-distance measurement reported there.

Still new (not found): testing whether a non-semantic inference-time perturbation moves a chat model specifically toward its own base checkpoint, against noise-matched controls, while J-lens report function is preserved.

Corrected statement: "Building on Anthropic's suggestion that base models show a workspace without a self, we give the first test, to our knowledge, of whether a content-free perturbation moves a chat model toward its own base along self-related directions, beyond dose-matched noise, while J-lens report function survives."

Confidence: about 70%. Controls needed: generic degradation can shrink projections and look like regression, so require specificity toward the base, not just loss of the Assistant signal.
