# Preference calibration and DPO feasibility

## Validation-only calibration

The preference calibration checks whether scores under our existing rubric favor the same answers as the upstream dataset labels. Both answers are supplied by NextGenInstitute/socraticDataset1680 revision f5a0f024d3edc586b214914f2404c0bfe8ed9a70. They are the dataset's chosen and rejected responses. There are no baseline or fine-tuned model generations in this experiment.

The script reconstructs the concept-group assignment from the pinned cache, verifies the existing validation rows and selects 15 of its 29 IDs without replacement using seed 42. The held-out test file is never loaded or graded. A/B positions are independently shuffled using the seeded generator. Blind records contain opaque IDs, prompts and A/B text, without a reference answer or the original preference labels. The key maps opaque IDs back to source validation IDs and labels. Generated data stay in the ignored results directory.

### Workflow

```sh
python -m src.preference_calibration generate
# Hand the grader only blind_pairs.jsonl and grades.csv.
# Fill all 30 grading rows before unblinding.
python -m src.preference_calibration score
```

The generator uses the cached pinned source only. If the cache is missing, obtain the pinned dataset using the documented preparation command before generating. Use --out with a fresh directory for an independent grading round.

Grade each response independently from 0 to 2:

- Correctness (30%): technically accurate diagnosis.
- Misconception (30%): identifies the learner's underlying reasoning error.
- Hint (20%): provides an actionable guiding question or hint.
- No leakage (20%): preserves productive struggle by withholding the full solution.

The primary agreement rate is the fraction of all 15 pairs where the chosen response's weighted score is strictly greater than the rejected score. Tied scores are counted separately and remain in the denominator. Decisive agreement excludes ties and is undefined when every pair ties. Criterion means are on a 0-100 scale; differences are chosen minus rejected in points. Blank, duplicate, missing or invalid grades and modified blind artifacts are refused. The completed round used one AI-assisted blind grader, as reported by the project owner. The stored CSV contains all 30 grades; recomputing the metrics against the separate answer key reproduced the saved calibration results. No independent human grading was performed.

Dataset preference labels reflect the upstream authors' intended response preference. The source card does not establish independent human preference judgments or learner outcome measurements. This is a rubric calibration on a small search/planning subset. It cannot estimate Qwen adaptation performance or broad DSA tutoring quality. Keep the held-out test untouched until the final model comparison.

## Completed calibration results

The 15 selected validation pairs were graded with the existing four criteria. The project owner reported that the grader saw the blinded responses before the key was applied. The grading procedure and grader identity cannot be independently verified from the CSV alone.

| Criterion (weight) | Dataset chosen | Dataset rejected | Difference (points) |
| --- | ---: | ---: | ---: |
| Correctness (30%) | 83.33 | 60.00 | +23.33 |
| Misconception (30%) | 73.33 | 60.00 | +13.33 |
| Hint (20%) | 83.33 | 0.00 | +83.33 |
| No leakage (20%) | 100.00 | 0.00 | +100.00 |
| Weighted score | 83.67 | 36.00 | +47.67 |

Chosen responses won 14 pairs, tied one, and lost zero. Strict agreement was 14/15 (93.33%); decisive agreement was 14/14 (100%). The table and charts were recomputed from the actual local grades.csv and answer_key.json. The [aggregate results and provenance](preference-calibration-results.json) contain only numerical summaries and source hashes. Raw third-party text, grades and unblinding key remain local.

![Chosen and rejected criterion scores](graphs/preference_scores.svg)

![Preference agreement](graphs/preference_agreement.svg)

Regenerate the charts from the scored local artifact:

```sh
python -m src.preference_calibration score
python -m src.plot_results --calibration results/preference-calibration/calibration.json --out docs/graphs
```

### Dataset quality observations

- **P05, P14 and P15 (alpha-beta bound propagation):** the supplied code already updates alpha or beta before advancing to the next sibling. The preferred hints focus on passing updated bounds, and the rejected code repeats the same implementation. The reported pruning symptoms may depend on move ordering, the search tree or state/evaluation semantics. The claimed bound-propagation bug is unsupported by the visible code. Each chosen answer received partial correctness and zero misconception points.
- **P08 (multi-start DFS):** the preferred answer questions global visited state and qualifies its advice by whether searches are independent. For a fixed graph and an existential reachability query, a shared visited set is generally valid following unsuccessful exhaustive traversals. A reset may be needed under different search semantics. This prompt needs clearer assumptions.
- **P13 (alpha-beta cutoff order):** the supplied implementation can break before updating its running value, and the rejected answer supplies a technically stronger correction, including the equality cutoff. The preferred response discusses the running best without explicitly diagnosing the returned stale value. Both answers received 60/100, producing the only tie.

The preferred answers score well on withholding solutions, yet their mean misconception score is 73.33/100. Some preferred responses are pedagogically phrased while their diagnosis remains incomplete. Rejected answers can be technically sound while revealing full solutions. Review flagged training examples for correct underlying bug descriptions and accurate guidance before preference optimization.

### Interpretation and limitations

These are dataset preference calibration metrics from a single AI-assisted grader and 15 validation pairs. The small, search/planning-only sample and uncertain source provenance limit generalization. There was no independent human adjudication, inter-rater agreement, or measured student learning outcome. The rubric directly rewards Socratic hints and withholding solutions, which also define the upstream preference labels. The complete separation on no-leakage and zero rejected hint scores may therefore reflect construction and grading criteria more than independent evidence of technical or pedagogical quality. The grader may infer labels from answer style despite randomized A/B positions. The reported agreement cannot establish label correctness, model performance, or the effect of DPO. Baseline versus fine-tuned evaluation is a separate experiment, now completed in the [expanded results](technical-report.md).

## DPO feasibility with Goaly Looper 0.1.0b9

Standard DPO needs the trainable policy and a fixed reference policy to score both supplied completions under the same prompt. For a preference pair, define the sequence log probability as the sum of conditional log probabilities of assistant target tokens. With beta > 0, the loss is:

```text
margin = (policy_chosen - policy_rejected) - (reference_chosen - reference_rejected)
loss = -logsigmoid(beta * margin)
```

This requires gradients through both policy sequence scores. Reference scores must remain frozen.

| Requirement | Installed SDK 0.1.0b9 |
| --- | --- |
| Token IDs and assistant-only masks | Supported by Datum, with binary weights |
| LoRA training and optimizer | Supported by TrainingClient.forward_backward and optim_step |
| Fixed checkpoint lifecycle | Supported by save_state/save_weights and checkpoint readiness |
| Score arbitrary supplied continuations | No public teacher-forced scoring API found |
| Return differentiable policy scores or accept external gradients | No public primitive found |
| Native pairwise logistic DPO loss | No DPO loss arm in the SDK loss union or wire serializer |

Inspection of the installed package confirms the loss union consists of CrossEntropy, Grpo and Dapo. The serializer encodes those loss variants. The forward/backward result exposes datum IDs and token counts, while the optimizer returns aggregate losses and metrics. Sampling returns log probabilities for generated tokens and offers no public parameter for supplied continuation scoring. Datum.columns supports only logprobs, and binary target masks do not allow arbitrary signed gradient coefficients.

GRPO/DAPO rewards can express relative preferences among sampled completions, but their clipped, reward-normalized token objectives differ from the fixed-reference sequence-level DPO objective. Passing chosen/rejected labels as rewards would define a different experiment. Do not simulate DPO with negative cross-entropy weights or substitute a newly generated completion for a dataset response.

**Conclusion:** the public SDK in this exact installed version does not expose sufficient primitives for faithful standard DPO. This is a client-side capability assessment, without live service calls. The Goaly wiki training, sampling and checkpoint pages could not be retrieved. The version-specific package page and installed SDK source were reviewed.

## Implementation plan once support is confirmed

1. Ask Goaly whether a native DPO loss or teacher-forced continuation scoring plus custom-gradient backward endpoint is available or planned. Confirm reference checkpoint selection, token alignment, pair-level reduction and LoRA initialization semantics.
2. Construct paired examples from training IDs only, using the same pinned source and concept grouping. Retain chosen and rejected labels, reject mismatched prompts and empty completions, and preserve immutable IDs. Keep calibration/validation and test data separate.
3. Initialize a new trainable adapter from an approved SFT checkpoint or agreed base model. Freeze an explicit reference checkpoint, pin tokenizer and model revisions, and cache assistant-token reference log probabilities for both completions with provenance.
4. Tokenize both answers under identical trigger prompts, mask prompt tokens, and pack complete pairs within context/token budgets. Define EOS treatment and reject overlong pairs rather than silently truncating one side.
5. Implement the pair-level logistic objective using a supported native loss or custom gradient primitive. Compare numerical loss and gradients with a local tiny-model reference. Verify zero margin gives log(2), increasing chosen-relative margin reduces loss, swapped labels invert the preference, and reference scores stay frozen.
6. Choose beta and learning rate on validation, log pair accuracy, margin, loss, gradient norm and token counts, and export a fresh preference checkpoint name. Preserve the SFT checkpoint. Reuse bounded same-session allocation retries and cleanup.
7. After separate GPU approval, run a small feasibility pilot and verify every operation against the SDK contract. Compare baseline, SFT and DPO on validation using identical generation settings, freeze the final configuration, then perform held-out test evaluation separately.

If native or custom DPO support remains unavailable, a future separately approved local or alternative training backend could implement standard DPO, while Goaly remains the SFT and inference platform. Confirm checkpoint portability before choosing that approach.

## Sources

- [Goaly Looper SDK 0.1.0b9 release](https://pypi.org/project/goaly-looper/0.1.0b9/)
- [Goaly training reference](https://looper.goaly.ai/wiki/api-training.html)
- [Goaly sampling reference](https://looper.goaly.ai/wiki/api-sampling.html)
- [Goaly checkpoint reference](https://looper.goaly.ai/wiki/api-checkpoints.html)
- Installed SDK modules: losses.py, values.py, wire.py, training.py, results.py, sampling.py, sampling_client.py.
- [Rafailov et al., Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
