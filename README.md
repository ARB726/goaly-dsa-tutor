# Think Aloud DSA: Goaly Looper recipe

A lightweight experiment to see whether supervised fine-tuning with LoRA improves an instruction model's Socratic coding feedback.

**Status:** starter implementation, not a completed model training result. No Looper GPU calls have been made. Actual model choice, project ID, compute credits, training API response, and tokenizer behavior must be verified before a real run. The supplied 15 original examples are deliberately tiny smoke-test data, not an adequate training/evaluation benchmark.

## Setup (Python >=3.12)

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy .env.example to .env and enter your project identifier (not necessarily the organization ID), approved catalog model's exact Hugging Face ID, and your Looper API key. Never commit or share the key. The SDK is pinned to beta version 0.1.0b9, published by Goaly; its inspected types are used in the training and sampling code. Verify model availability in your portal and that the account has credits. See https://looper.goaly.ai/wiki/ and https://pypi.org/project/goaly-looper/0.1.0b9/.

## Offline tests

```sh
python -m unittest discover -s tests -v
python -m src.prepare_dataset
```

The smoke dataset is authored for this recipe, to exercise the pipeline. It is far too small for conclusions. For the candidate dataset, read and verify the PACT license and rights of the upstream problem text before using or publishing it. The dataset card describes 227 synthetic tutor exchanges and lists an MIT license, but upstream LeetCode content requires review. If rights cannot be confirmed, use an original larger teaching dataset instead.

Candidate: https://huggingface.co/datasets/AndreiSobo/PACT-Socratic-Coding-Tutor

After that review:
```sh
python -m src.prepare_dataset --source pact --rights-reviewed
```

The split is reproducible and groups rows by problem title; inspect grouped titles and possible near duplicates before trusting it. The model sees the tutor system prompt and student question, but loss weights are 0 on those tokens and 1 on the response tokens. The template prefix must match exactly.

## Dry run, then approved run

Dry runs tokenize and validate input locally but may download tokenizer assets. They do not call Looper. Inspect the number of steps/tokens and compare it with available credits before executing. Use a *fresh checkpoint name* for different experiments to avoid replacing earlier weights.

```sh
python -m src.experiment baseline --output results/baseline.jsonl
python -m src.experiment train --output results/train.jsonl
```

Only with approved credits and a verified model:
```sh
python -m src.experiment baseline --output results/baseline.jsonl --execute
python -m src.experiment train --checkpoint dsa-tutor-v1 --output results/train.jsonl --execute
python -m src.experiment finetuned --checkpoint dsa-tutor-v1 --output results/finetuned.jsonl --execute
```

Training calls forward_backward with CrossEntropy (assistant-only masking), awaits completion, then optim_step. It records mean step loss, gradient norm, and token counts; exports weights and waits for the checkpoint. Initial values: rank 16, LR 1e-4, 2 epochs, at most 40 optimizer steps, batches up to four sequences, maximum 2048 tokens per example. These are unvalidated starting values and may need changes according to the model catalog, credit balance, and Looper capacity.

Both baseline and fine-tuned generation use the same prompt, test split, tokenizer and greedy decoding (128 generated tokens max). Use validation for tuning, then freeze the experiment and compare on the untouched test split. If a job fails or times out, check the portal for active work rather than blindly retrying.

## Blind evaluation

```sh
python -m src.evaluate blind
```

Read results/blind_pairs.jsonl and enter scores in results/scores.csv without opening blind_key.json. Score 0 (fail), 1 (partial), 2 (strong) for each:

- correctness (30%): technically valid claim; does not invent a bug.
- misconception (30%): identifies the student's actual reasoning mistake.
- hint (20%): actionable question or hint, aligned to learner's attempt.
- no_leakage (20%): no complete solution or direct code fix.

```sh
python -m src.evaluate score
```

This reports a paired mean on a 0–100 scale and a percentage-point difference after unblinding. Small samples, synthetic data, one grader, and possible memorization limit conclusions. Record qualitative failure examples, training loss, tokens, and platform issues. Do not present smoke data or fabricated results as evidence of model improvement.

## Feedback for Goaly

Record actual observed project setup friction, model discovery, error messages (redact credentials), GPU readiness, checkpoint time, and suggestions. Prepare a concise report about what worked, what failed, and what was learned. Do not claim results until the experiment runs.
