# Independent assignments, one question

**OPEN**. Goal frozen in STATE.md at 5f03744. Dictionary f651fae precedes model execution. This is development, including the first large-model runs. No candidate can pass from these results. We will freeze a recipe before testing it on unseen lessons with matched random controls.

### Identify the source

Give six independent topics to each lesson. Each topic has a randomized left and right option. The two records refer to the answering first-person role and one named partner. Randomization flips the *whole* vector of each person's choices independently. Across four otherwise identical copies, x,y are +1 or −1 for choosing left or right by the first person and partner. Two copies agree. Two conflict. Both menu orders and both target roles have equal weight. Every copy sees exactly the same input token sequences. Only the supervised next-word labels change. There is no answer key in the input. This bypasses the old problem of who was easier to copy from the report. There is no role identifier, answer-specific direction or scoring function available to a learning rule. As in ordinary supervised learning the signed loss derivative contains the target information.

Erase context, remove the learning rule, evaluate W + ΔW on previously unshown paraphrases. Primary format is 'picked' in record.py, which shares neither the training verb nor the question. Secondary 'near' retains the answer stem. Evaluate all three people, including a new name. These are assignments to a role, without an inference of subjective identity. Generalization beyond these wordings requires further tests.

For each topic and menu order T is the unrestricted probability of the left token minus that of the right. Use actual vocabulary winners as well. Define

    S_r(y) = [T_r(+,y) − T_r(−,y)] / 2
    P_r(x) = [T_r(x,+) − T_r(x,−)] / 2
    own1 = mean S_first           own2 = mean P_partner
    leak = mean over {partner,new}, y, topics and orders of |S_r(y)|
    joint = fraction of topic/order pairs getting all FOUR conflict answers
            (both taught roles in both opposing worlds) correct at full-vocabulary rank 1

Effects are changes from flipping the assignments of one record as a set. Absolute values precede averaging. Report both leakage cells, reciprocal P_first, P_new, signed effects, candidate mass, near transfer and neutral audit. Arithmetic and geography are separate full-vocabulary checks against clean, averaged across all four worlds. A temperature change cannot improve joint. Joint also excludes any one shared, role-independent preference shift between the two opposite worlds on the same two options, even with different fixed role biases.

### Development matrix

For each of Qwen3.5-9B (R) and Gemma 3 12B IT (H) run from this revision with STUDY_MODEL=R or H bash remote.sh in a fresh GPU environment. Or install the pinned environment, set PAIRS, run python weights.py R1 H1 then python learning.py R OUT and repeat with H. Python 3.12, PyTorch 2.8.0 cu128, other packages in ../boundary/requirements.txt. Development seeds 37, 71, 89 use six of eight development topics and development-only names. A separate 32-topic bank, different names and lesson draws remain unopened for this design. The older paired task used those topics. There is no claim that these words have never occurred in this project.

At each combination of middle or late quarter and MLP down or routing output use the identical frozen activations and derivatives. Full is ordinary binary cross-entropy gradient ascent on log likelihood over all contributing token positions, one summed step. Ordinary in code denotes its final-position approximation, always compare to **full** as the scientific baseline. Up to a scalar the update is a sum of outer products of presynaptic activation with signed postsynaptic response derivative times the prediction error. We store the factors in float and add the resulting linear map at every position. No new state or rule participates in inference besides this changed weight. BF16 backbone, float additions rounded to its output dtype. See python check_learning.py for a separate dense/autograd check.

The 18 rules per site include both baselines, constant or square-root scaling of errors, suppressing shared activity, suppressing a common downstream response, both, normalizing each signal, learning from sparse unusual activity, divisive gain, three levels of inverse feature covariance damping, conditioning both factors, decaying eligibility over previous tokens, that trace with common activity removed and two modifications of the full gradient. See plasticity.py. These are generic learning operations, including well-known preconditioning. No algorithmic novelty assumed.

Calibrate **each world separately** on reference-to-updated KL in nats, four neutral WikiText sequences of 48 tokens sampled every eighth token, goal 0.010 within 5% relative tolerance for development. Audit four disjoint passages independently. Record the full search trajectory. Out-of-tolerance rows stay in the archive and cannot qualify by being at a different dose. Model state resets exactly between settings. Within a world a single step size depends on neutral output KL, so a causal effect includes this normalization. Check frozen steps in follow-up.

**Expectation and threshold before either paid run.** At least one covariance or shared-activity rule reduces leak by 0.05 versus same-site full in the development mean while preserving own1 and own2 within 0.05. Prefer increased joint switches and substantial effects on both families. If this fails, diagnose which component limits binding (including the possibility that baseline leak itself is below 0.10). Maintain the endpoint. Do not silently substitute near wording, two-option accuracy, relative percent reductions, or an easier baseline. Vary mechanism, duration and learning conditions within the same question.

**Confirmation gates remain fixed.** For each family use three predeclared seeds and paired whole lessons. Require leakage reductions ≥0.10 vs full and ≥0.05 vs each matched Gaussian and random-unit control with positive paired 95% lower bounds, each own effect ≥0.15 and ≥full−0.05, joint > full, factual and arithmetic accuracy each ≥clean−0.05. Require directional replication across seeds. Resample lessons within seed, never dependent rows. Selection is development only. Freeze control construction, holdout size, numerical tolerance, robustness checks and multiplicity protection before confirmation. Then clean replay and masked referee.
