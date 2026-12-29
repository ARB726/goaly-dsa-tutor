# Goaly DSA Tutor

Research on Socratic feedback using Qwen3.5-4B, Goaly Looper and supervised LoRA adaptation. The evaluated data covers Classical Search & Planning, a narrow subset of DSA-related topics.

## Completed expanded experiment

The completed local artifacts were independently recomputed using the existing 30/30/20/20 evaluation rubric. No GPU jobs were launched during finalization.

| Observation | Baseline | Fine-tuned |
| --- | ---: | ---: |
| Validation weighted score (29 pairs, /100) | 57.93 | 80.52 |
| Held-out test weighted score (33 pairs, /100) | 62.88 | 85.61 |
| Test generated tokens | 6,815 | 3,749 |
| Test length terminations | 4/33 | 0/33 |

The split contains **285 training, 29 validation and 33 test examples**. Training completed **144 optimization steps**, processing **217,234 input tokens**; loss decreased from **2.239326 to 1.113878** (endpoint comparison, not a monotonic trajectory). On test, fine-tuning won **22** pairs, tied **6** and lost **5**. The mean paired score difference was **+22.73 points**. Generated tokens fell **44.99%**; this measures response length, not latency, billing or learner benefit.

Checkpoint **dsa-tutor-v2** was saved and used for the completed fine-tuned evaluations. Successful fine-tuned inference supports checkpoint availability; a separate checkpoint-ready receipt is not present in the audited files. No remote checkpoint inspection was performed in finalization.

![Expanded training loss](docs/graphs/loss.svg)
![Expanded gradient norm](docs/graphs/grad_norm.svg)
![Validation and test scores](docs/graphs/evaluation_scores.svg)
![Test criterion scores](docs/graphs/test_criteria.svg)
![Token efficiency](docs/graphs/generated_tokens.svg)
![Truncation](docs/graphs/truncation.svg)
![Paired outcomes](docs/graphs/paired_outcomes.svg)

See [validation criteria](docs/graphs/validation_criteria.svg), [aggregate numeric results](docs/experimental-results.json) and the [technical report](docs/technical-report.md) for methodology, history, evidence limits and reproduction commands.

## Three separate experiments

- **Pilot:** six optimization steps, loss 3.312910 to 1.074668; checkpoint dsa-tutor-v1 was previously reported by the owner as ready. Two initial baseline responses did not constitute a paired evaluation.
- **Dataset preference calibration:** 15 upstream chosen/rejected validation pairs; one AI-assisted grading round gave 14 chosen wins and one tie (93.33% strict agreement), with a 47.67-point difference. This measures agreement with dataset preferences, not model improvement. See [calibration workflow](docs/preference-learning.md). No DPO experiment is claimed.
- **Expanded model evaluation:** 144 completed steps, separate 29-pair validation and 33-pair held-out test comparisons reported above. These replace the earlier planned-only status.

## Offline verification

Use Python 3.12 and `requirements.txt` (the Looper SDK is pinned; other dependencies use version ranges). Credentials stay in the ignored `.env`; see `.env.example` for variable names.

```sh
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m compileall -q src
python -m unittest discover -s tests -v
python -m src.prepare_dataset
```

With the existing private expanded artifacts available locally:

```sh
python -m src.final_results
python -m src.evaluate score --results results/hf_validation/official --data-dir data/prepared_hf --split validation
python -m src.evaluate score --results results/hf_test --data-dir data/prepared_hf --split test
```

`src.final_results` audits split isolation, all response metadata and prompt/reference alignment; it cross-checks rubric aggregation with exact rational arithmetic. It converts validation opaque IDs and A/B assignments to the official evaluator format in a separate ignored directory, preserving every assigned grade by example and model. The original grading files remain intact. It publishes aggregate numbers and SVGs only. Public CI uses synthetic fixtures and committed aggregate data; it cannot reproduce private grading without the local records.

## Method and interpretation

The dataset revision is `f5a0f024d3edc586b214914f2404c0bfe8ed9a70`. Concept-grouped splits use seed 42; normalized concept, prompt and ID overlaps are rejected. Preferred responses alone train assistant-only cross entropy. Rank 16 LoRA uses learning rate 0.0001, two epochs, batches of four, a 4096-token step budget and 2048 maximum sequence length. Inference uses temperature 0 and a 384-token cap. Each response receives 0/1/2 for correctness (30%), misconception identification (30%), hint quality (20%) and avoiding solution leakage (20%), scaled to 100.

Historical sampler allocations timed out after 900 seconds. December 29, 2026 reruns produced baseline and fine-tuned smoke outputs, completed expanded training, and complete validation/test outputs. GPU availability, backend scheduling and worker provisioning are possible explanations, not established findings. The underlying timeout cause remains **unconfirmed**. See the report for evidence and the exact reproduction commit and commands. Reproduction commands that use `--execute` are historical workflow documentation; finalization runs only offline checks.

Evaluation used **single AI-assisted grading**, with potential evaluator bias and no independent human evaluation. Samples are small; dataset provenance is uncertain; coverage is restricted to search/planning. Exact overlap checks cannot rule out semantic duplication or pretraining contamination. Validation was also used for preference calibration, so it is not an untouched independent assessment. There is no claim of statistical significance or measured learning outcomes. These descriptive rubric scores do not establish improved student learning or broad DSA competence.

All original local experiment files, checkpoints and credentials are preserved. Third-party examples, prompts, generated responses, blind keys and private session identifiers are excluded from this publication.
