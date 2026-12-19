# Goaly DSA Tutor

Research experiment using Qwen3.5-4B and Goaly Looper to identify student misconceptions and provide Socratic hints without revealing complete solutions.

## Experiment status

The initial LoRA rank-16 run completed six optimizer steps. The recorded training loss went from 3.312910 to 1.074668 and the gradient norm from 8.922682 to 4.319181. The project owner independently verified checkpoint dsa-tutor-v1 as ready_to_use at step 6. Two initial baseline responses exist locally. Subsequent baseline and fine-tuned sampler creation timed out after 900 seconds. No paired evaluation results are available.

The expanded dataset contains 347 examples (285 train, 29 validation, 33 test). A repeated offline dry run on the local prepared split planned 144 steps and 217,234 input tokens. The new training experiment will use dsa-tutor-v2.

![Observed training loss](docs/graphs/loss.svg)
![Observed gradient norm](docs/graphs/grad_norm.svg)

## Setup

Use Python 3.12.

```sh
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Copy .env.example to .env and set LOOPER_PROJECT, LOOPER_MODEL (the exact supported model ID), and LOOPER_API_KEY. Keep secrets local. The SDK is pinned to 0.1.0b9.

## Architecture

Dataset preparation selects Classical Search & Planning examples, normalizes groups, deduplicates prompt/answer pairs, and splits by concept with seed 42. An audit rejects cross-split IDs, normalized concepts and normalized prompts. The Hugging Face revision is pinned to f5a0f024d3edc586b214914f2404c0bfe8ed9a70.

The runner tokenizes Qwen chat messages locally, masks non-assistant loss tokens and batches by size and token budget. Looper executes training and sampling in a bounded session. Training records step loss and gradient norm; the checkpoint is exported and readiness awaited. Inference stores validated responses atomically with a provenance manifest and resumes missing IDs. Evaluation presents randomized pairs to a human grader and reports weighted and per-criterion scores, paired differences, wins/ties/losses, response tokens and truncation.

## Reproduce locally

Review the upstream dataset terms before using or redistributing its content. Downloaded examples and generated results are ignored by Git.

```sh
python -m src.prepare_hf
python -m src.experiment train --config configs/hf_experiment.json --data-dir data/prepared_hf --output results/train-v2.jsonl
python -m src.experiment baseline --config configs/hf_experiment.json --data-dir data/prepared_hf --split validation --output results/v2/validation/baseline.jsonl
python -m src.plot_results --training results/train.jsonl
```

Dry runs may download tokenizer assets and make no Looper calls. The expanded config uses rank 16, learning rate 0.0001, two epochs, batches of four, 4096 tokens per step, 2048 maximum sequence length and 384 generated tokens.

## Approved GPU experiment

Run these commands only once GPU availability and spend are approved. Use validation for development and freeze settings before held-out test evaluation.

```sh
python -m src.experiment train --config configs/hf_experiment.json --data-dir data/prepared_hf --checkpoint dsa-tutor-v2 --output results/train-v2.jsonl --execute
python -m src.experiment baseline --config configs/hf_experiment.json --data-dir data/prepared_hf --split validation --output results/v2/validation/baseline.jsonl --execute
python -m src.experiment finetuned --config configs/hf_experiment.json --data-dir data/prepared_hf --split validation --checkpoint dsa-tutor-v2 --output results/v2/validation/finetuned.jsonl --execute
```

Creation waits up to 900 seconds per attempt, twice by default, with the same creation key within one session. Adjust --gpu-timeout, --creation-attempts and --retry-delay if needed. A timeout may leave accepted work alive. Session closure schedules asynchronous retirement; check the portal before starting a new session after a failure. Never reuse an existing checkpoint name. Resume sampling with the exact same arguments and output path. Legacy outputs without a manifest require a fresh path. Training interruption requires a fresh experiment name/output; training resume is not implemented.

## Validation and held-out test evaluation

First grade the validation outputs and finalize the configuration and checkpoint selection.

```sh
python -m src.evaluate blind --results results/v2/validation --data-dir data/prepared_hf --split validation
# Grade both responses in the validation scores.csv.
python -m src.evaluate score --results results/v2/validation --data-dir data/prepared_hf --split validation
```

After freezing the experiment, and only with GPU spend approval, generate final test responses in a separate directory.

```sh
python -m src.experiment baseline --config configs/hf_experiment.json --data-dir data/prepared_hf --split test --output results/v2/test/baseline.jsonl --execute
python -m src.experiment finetuned --config configs/hf_experiment.json --data-dir data/prepared_hf --split test --checkpoint dsa-tutor-v2 --output results/v2/test/finetuned.jsonl --execute
```


```sh
python -m src.evaluate blind --results results/v2/test --data-dir data/prepared_hf --split test
# Grade both responses using scores.csv without opening blind_key.json.
python -m src.evaluate score --results results/v2/test --data-dir data/prepared_hf --split test
python -m src.plot_results --training results/train-v2.jsonl --comparison results/v2/test/comparison.json
```

Grade each criterion 0 (fail), 1 (partial), or 2 (strong). Correctness and misconception identification each carry 30%, useful hint and avoiding solution leakage each carry 20%. Scores are scaled to 0-100; positive paired differences favor fine-tuning. Truncation means the SDK reported length termination. Preserve the blind materials after grading.

The [pinned dataset card](https://huggingface.co/datasets/NextGenInstitute/socraticDataset1680/blob/f5a0f024d3edc586b214914f2404c0bfe8ed9a70/README.md) describes curated English-language AI education preference pairs and lists Apache-2.0. It does not establish whether the examples came from real learners, how they were generated or reviewed, or the provenance of every code snippet. This implementation uses only preferred responses for supervised fine-tuning. The selected 347 examples concern AI search and planning (including graph search, A* and minimax). The other four AI curriculum domains are excluded. Coverage of arrays, hashing, sorting, trees, linked lists, dynamic programming and general interview DSA is not established. The exact leakage audit cannot rule out semantic duplicates or pretraining contamination. Six training steps cannot establish tutoring improvement.

See [technical report](docs/technical-report.md) and [official SDK release](https://pypi.org/project/goaly-looper/0.1.0b9/).

## Preference calibration

On the preference-learning branch, run the offline 15-pair validation rubric calibration before considering preference optimization. The chosen/rejected texts are upstream dataset responses. The completed single AI-assisted blind grading round obtained 93.33% strict preference agreement (14 chosen wins, one tie), with a 47.67-point weighted score difference. These metrics concern upstream dataset response labels; baseline and fine-tuned model performance remain unmeasured. See [calibration workflow and DPO implementation plan](docs/preference-learning.md).
