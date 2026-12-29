# Technical report for Beibei Zhu, Goaly

## Objective and experimental distinctions

Evaluate whether supervised LoRA adaptation of Qwen3.5-4B produces more useful Socratic feedback on search/planning exercises: identifying misconceptions and providing hints while withholding complete solutions. The results describe response rubric scores, not educational effectiveness.

The **pilot** completed six steps with loss 3.312910 to 1.074668 and gradient norm 8.922682 to 4.319181. The owner previously verified dsa-tutor-v1 as ready at step 6. Two original baseline responses were insufficient for paired evaluation. Its telemetry remains in `results/train.jsonl`; the published loss/gradient graphs now show the expanded experiment, not the pilot.

The separate **dataset preference calibration** compared 15 upstream chosen/rejected validation response pairs using single AI-assisted blind grading. It found 14 chosen wins, one tie, 93.33% strict agreement and a 47.67-point weighted difference. This checks the rubric against dataset labels, not baseline/fine-tuned performance. No DPO training or preference-optimization outcome is claimed. See [calibration details](preference-learning.md).

The **expanded experiment** completed 144 steps and evaluated generated responses on all 29 validation and 33 held-out test examples. Earlier documents describing these steps as merely planned are superseded by the completed records audited here.

## Dataset and methodology

NextGenInstitute/socraticDataset1680 is pinned to revision `f5a0f024d3edc586b214914f2404c0bfe8ed9a70`. The prior dataset audit reports 1,680 examples across five AI areas; selecting Classical Search & Planning yields 347. Concept-grouped splitting with seed 42 produces 285 train, 29 validation and 33 test examples. The final offline audit rechecks normalized concept, prompt and ID separation. It does not independently re-download the upstream dataset.

Only preferred responses are used for supervised assistant-only cross entropy with Qwen chat templating. `configs/hf_experiment.json` specifies rank 16, AdamW learning rate 0.0001, two epochs, batch size four, 4096 tokens per step, maximum sequence length 2048 and a 384-token generation cap. The runner sets maximum gradient norm 1.0 and temperature 0. Both models receive matching prompts and references within each split. The existing pipeline checks output completeness, group, prompt, reference, nonempty response, token bounds and finish reason. Validation precedes test in local file timestamps. A contemporaneous configuration-freeze attestation is not present, so strict preregistration or absence of all test-informed decisions cannot be certified.

The rubric assigns 0 (fail), 1 (partial), or 2 (strong) for correctness, misconception identification, useful hint and avoiding solution leakage. Weights are 30%, 30%, 20%, 20%. A response's score is `(30*c + 30*m + 20*h + 20*l)/2`; model scores average across examples. A win/tie/loss compares paired weighted scores. Criterion means scale grades by 50. Truncation is SDK `finish_reason=length`, not a subjective assessment of completeness.

## Verified completed results

| Training observation | Value |
| --- | ---: |
| Completed optimization steps | 144 (contiguous 1-144) |
| Processed input tokens (sum of step num_tokens) | 217,234 |
| First recorded loss | 2.239326 |
| Last recorded loss | 1.113878 |
| First / last gradient norm | 4.086015 / 7.553980 |

Loss endpoints show optimization on training examples. Loss and gradient norm fluctuate; neither is a held-out quality measure. Input tokens include the runner's processed sequences and are not a count of unique tokens or assistant-only supervised tokens.

| Evaluation observation | Validation | Held-out test |
| --- | ---: | ---: |
| Paired examples | 29 | 33 |
| Baseline weighted score /100 | 57.93 | 62.88 |
| Fine-tuned weighted score /100 | 80.52 | 85.61 |
| Mean paired difference, points | +22.59 | +22.73 |
| Fine-tuned wins / ties / losses | 19 / 5 / 5 | 22 / 6 / 5 |
| Baseline / fine-tuned generated tokens | 5,960 / 3,508 | 6,815 / 3,749 |
| Baseline / fine-tuned mean tokens | 205.52 / 120.97 | 206.52 / 113.61 |
| Baseline / fine-tuned truncations | 3/29 / 0/29 | 4/33 / 0/33 |

Test generated tokens decreased 44.99%; length terminations decreased from 12.12% to 0%. These are descriptive response-length measures. No latency, cost, GPU utilization or learner outcome measurements were made.

| Criterion (/100) | Validation baseline | Validation tuned | Change | Test baseline | Test tuned | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Correctness | 46.55 | 72.41 | +25.86 | 51.52 | 77.27 | +25.76 |
| Misconception | 50.00 | 74.14 | +24.14 | 59.09 | 84.85 | +25.76 |
| Hint quality | 44.83 | 82.76 | +37.93 | 48.48 | 84.85 | +36.36 |
| No solution leakage | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 |

The leakage criterion is saturated under the assigned grades; this is not proof that leakage is impossible. Displayed values are rounded only after aggregation; full precision is in [aggregate results](experimental-results.json).

Checkpoint **dsa-tutor-v2 was successfully saved and used** in the completed fine-tuned evaluation workflow. The runner awaits checkpoint readiness after saving, and completed fine-tuned outputs support availability. The audited local files contain no standalone checkpoint-ready receipt or exported checkpoint metadata. Finalization did not query the service, independently verify current remote checkpoint status, or alter any checkpoint.

## Audit and grading conversion

The finalizer reads `results/hf/train.jsonl`, both models' files under `results/hf_validation` and `results/hf_test`, and the three `data/prepared_hf` splits. It verifies all counts, contiguous steps, token sums, endpoints, split isolation, response alignment and metadata. The official `src.evaluate.aggregate` is cross-checked with an independent exact-rational weighted-score computation for every example/model, plus separate criterion means. The complete recomputed test comparison matches the pre-existing local `comparison.json`, including paired scores and generation metadata. Final review also recomputed all four expanded inference manifest fingerprints offline using the cached tokenizer, local model/project settings, dsa-tutor-v2 checkpoint selection, configuration, split and tokenized prompts; all matched. An offline training dry run reproduced 144 planned steps and 217,234 input tokens. These checks validate local provenance consistency without querying the service.

Validation was graded using opaque V IDs in `grades.csv` with `answer_key.json`. The adapter verifies original blind response texts and prompts against model outputs, maps IDs to prepared IDs, then remaps sides to the official seed-42 `blind_pairs` order. It checks equality of all four grades for each original example/model before and after conversion. It writes `blind_pairs.jsonl`, `blind_key.json` and `scores.csv` under the separate ignored `results/hf_validation/official` directory. The official directory also contains local response copies required by the evaluator CLI. Original grades, key, blind materials and outputs are preserved. This is a format conversion after grading, not a second grading round or evidence of renewed blinding. Running the official score command succeeds for the converted files.

Only aggregate metrics, numeric optimization telemetry and graphs are published. No pair identifiers, prompts, references, generated texts, third-party dataset content, credentials or private session/resource identifiers are added. Public CI can check aggregate internal consistency and synthetic behavior; exact regrading requires the private local files.

## GPU allocation investigation and December 29 reruns

Historically, baseline and fine-tuned sampler creation failed to become ready within 900 seconds. The installed goaly-looper 0.1.0b9 SDK's locally inspected documentation indicates accepted work may remain active after CreationTimeout. The runner retries creation using the same key within the same active session, waits at most 900 seconds per attempt with two attempts and 15-second initial retry delay by default, attempts sampler shutdown, and closes the session on exhaustion. Retirement is asynchronous. The observed behavior is a readiness deadline expiring, followed by successful later reruns. No backend allocation, scheduler or worker logs establish why readiness was delayed. This improves bounded handling; it does not identify the timeout cause.

On **December 29, 2026**, local smoke reruns produced baseline and fine-tuned outputs under `results/reproduction` (last writes approximately 15:50 and 15:55 local time). Expanded validation baseline completed around 16:09, training around 16:17, validation fine-tuned around 16:22, and held-out baseline/fine-tuned outputs around 16:34/16:38. File modification times are supporting local chronology, not authoritative service event logs. Successful reruns demonstrate that the workflow subsequently completed. GPU availability/capacity, backend scheduling/queueing, worker provisioning, loading, conversion or a transient service condition remain hypotheses; **the underlying timeout cause has not been confirmed**. Neither allocation latency nor billing/retirement behavior was measured.

Actionable platform feedback remains: expose queue/allocation/loading stages and estimated wait; provide confirmed cancellation/retirement; distinguish checkpoint readiness from sampler readiness; provide model-specific capacity guidance and a documented same-key retry example. These requests follow the observed timeout behavior, not a confirmed root-cause diagnosis.

## Reproduction

The exact source revision at the start of the completed-artifact audit, and the reproduction code baseline, is **`af6429a089880dac556da9686e8d9eed2ee0e3c1`**. The runner/configuration used for reproduction is unchanged by finalization. Artifact files do not embed a Git revision or full shell-command transcript; attribution of the historical executions to this revision cannot be independently certified from the files alone. The commands below reproduce the repository workflow with the actual artifact paths; they are not represented as recovered verbatim terminal history.

With Python 3.12, install `requirements.txt` (goaly-looper 0.1.0b9). Keep LOOPER_PROJECT, LOOPER_MODEL and LOOPER_API_KEY in local `.env`. Review upstream terms before acquiring data. Only the SDK version is pinned exactly; other requirements use version ranges, and the runner does not pin the tokenizer revision. There is no complete historical environment lock, so the commands document workflow reproduction rather than guaranteed bit-for-bit retraining. These setup/preparation commands may require downloads:

```sh
git checkout af6429a089880dac556da9686e8d9eed2ee0e3c1
python -m pip install -r requirements.txt
python -m src.prepare_hf
```

The following commands document remote reproduction only. **They were not run during finalization.** Existing completed paths and checkpoint names must be preserved: use a fresh isolated checkout/output area and a fresh checkpoint name for any future authorized training. A dry run omits `--execute`; tokenizer assets may still be required. Training resume is not implemented. Sampling can resume matching manifests with the exact original parameters. Do not automatically rerun these GPU commands.

```sh
python -m src.experiment baseline --data-dir data/prepared --output results/reproduction/baseline.jsonl --execute
python -m src.experiment finetuned --data-dir data/prepared --checkpoint dsa-tutor-v1 --output results/reproduction/finetuned.jsonl --execute
python -m src.experiment train --config configs/hf_experiment.json --data-dir data/prepared_hf --checkpoint dsa-tutor-v2 --output results/hf/train.jsonl --execute
python -m src.experiment baseline --config configs/hf_experiment.json --data-dir data/prepared_hf --split validation --output results/hf_validation/baseline.jsonl --execute
python -m src.experiment finetuned --config configs/hf_experiment.json --data-dir data/prepared_hf --split validation --checkpoint dsa-tutor-v2 --output results/hf_validation/finetuned.jsonl --execute
python -m src.experiment baseline --config configs/hf_experiment.json --data-dir data/prepared_hf --split test --output results/hf_test/baseline.jsonl --execute
python -m src.experiment finetuned --config configs/hf_experiment.json --data-dir data/prepared_hf --split test --checkpoint dsa-tutor-v2 --output results/hf_test/finetuned.jsonl --execute
```

For a new evaluation, run `python -m src.evaluate blind` with the relevant `--results`, `--data-dir data/prepared_hf` and `--split` before grading; fill both sides in `scores.csv` without consulting the key. Do not regenerate existing blind materials. For the completed records, return to the final-results branch and run only these offline commands:

```sh
git checkout develop/final-experimental-results
python -m compileall -q src
python -m unittest discover -s tests -v
python -m src.prepare_dataset
python -m src.final_results
python -m src.evaluate score --results results/hf_validation/official --data-dir data/prepared_hf --split validation
python -m src.evaluate score --results results/hf_test --data-dir data/prepared_hf --split test
```

The finalizer deterministically regenerates all expanded figures: [loss](graphs/loss.svg), [gradient norm](graphs/grad_norm.svg), [validation/test scores](graphs/evaluation_scores.svg), [validation criteria](graphs/validation_criteria.svg), [test criteria](graphs/test_criteria.svg), [generated tokens](graphs/generated_tokens.svg), [truncation](graphs/truncation.svg) and [paired outcomes](graphs/paired_outcomes.svg). Graphs use common zero baselines, numeric labels and scalable vector text; no inferential uncertainty is implied.

## Limitations

All completed comparisons use **single AI-assisted grading**, with potential evaluator bias and no independent human evaluation or inter-rater reliability measurement. A/B presentation reduces explicit model-label exposure but cannot hide stylistic cues, response length or evaluator preferences. The finalizer validates arithmetic and grade preservation, not the correctness of the subjective judgments. The audited grading metadata does not record an evaluator model/version or a full grading instruction transcript, limiting independent reproduction of the subjective grading round. Test n=33 and validation n=29 are small; no statistical significance is claimed. No measured learning outcomes, student trial, causal educational benefit or representative DSA benchmark result is claimed.

Dataset provenance remains uncertain. The previously inspected [pinned dataset card](https://huggingface.co/datasets/NextGenInstitute/socraticDataset1680/blob/f5a0f024d3edc586b214914f2404c0bfe8ed9a70/README.md) describes curated English-language AI education preferences and lists Apache-2.0, but does not establish real learner origin, generation/review procedures or provenance of every snippet. The final audit did not independently resolve these questions. Coverage is narrowly search/planning, including graph search, A* and minimax; representative arrays, sorting, hashing, linked lists, trees and dynamic programming coverage is not established. Exact overlap checks do not exclude semantic duplicates or model pretraining contamination. Validation was reused for dataset preference calibration and is not untouched. Only preferred responses train the model; upstream preferences are not independent ground truth for learning outcomes. Single checkpoint/model/configuration evaluation limits generality.
