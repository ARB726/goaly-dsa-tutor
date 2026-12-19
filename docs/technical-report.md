# Technical report for Beibei Zhu, Goaly

## Objective and methodology

Evaluate whether supervised LoRA adaptation of Qwen3.5-4B improves Socratic DSA feedback, specifically identifying misconceptions and providing guiding hints while withholding complete solutions.

The candidate dataset is NextGenInstitute/socraticDataset1680, pinned to revision f5a0f024d3edc586b214914f2404c0bfe8ed9a70. Filtering Classical Search & Planning yields 347 examples. Concept-grouped splitting (seed 42) yields 285 training, 29 validation and 33 test examples. The local prepared files passed normalized group, prompt and ID overlap checks. Training uses assistant-only cross entropy with Qwen chat templating. The expanded config uses LoRA rank 16, AdamW learning rate 0.0001, two epochs, four examples per batch, 4096 token budget and 2048 maximum sequence length. Greedy inference allows 384 new tokens.

## Observed results

The existing training log records six optimizer steps:

| Step | Loss | Gradient norm | Tokens |
| --- | ---: | ---: | ---: |
| 1 | 3.312910 | 8.922682 | 351 |
| 2 | 2.428020 | 6.471057 | 349 |
| 3 | 2.540739 | 6.095301 | 273 |
| 4 | 1.693756 | 4.639670 | 360 |
| 5 | 1.717072 | 4.644073 | 350 |
| 6 | 1.074668 | 4.319181 | 263 |

The checkpoint dsa-tutor-v1 was independently verified by the project owner as ready_to_use at step 6, rank 16. Two initial baseline outputs exist locally. A repeated offline expanded dry run reproduced 144 planned steps and 217,234 input tokens. These figures describe the plan; no expanded optimizer steps were executed. No expanded training or paired model evaluation has occurred. Loss reduction is evidence of optimization on the training examples; generalization remains unmeasured.

## GPU allocation issue

Both baseline and fine-tuned sampler creation failed to become ready within 900 seconds. The installed 0.1.0b9 SDK documents that CreationTimeout leaves accepted work potentially active and identifies its creation key, session and resource ID. The implementation now retries using the same key and active session, logs progress, and closes the session on exhaustion. Sampler shutdown is attempted after inference; closure retires resources asynchronously. Actual allocation, retirement latency and billing behavior have yet to be measured remotely.

## Actionable platform feedback

- Expose queue position, allocation stage and estimated wait time in readiness polling, distinguishing capacity waits from checkpoint conversion and model loading.
- Provide a documented cancellation operation and confirmation that resource retirement has finished, including for accepted creations whose receipt was lost.
- Surface session, creation and sampler IDs alongside portal diagnostics and credit consumption during pending allocation.
- Publish model-specific capacity/availability and guidance on safe timeout retries; provide an SDK example demonstrating same-key retry and bounded cleanup.
- Offer a small readiness probe or capacity preflight before an experiment spends credits.

## Limitations and next experiment

The pinned dataset card describes curated AI teaching preference pairs and labels the dataset Apache-2.0. It does not document the origin of every example, whether real learners supplied questions, the generation procedure, or independent annotation and quality checks. Synthetic origin cannot be established from the card alone. The full cached dataset contains 1,680 rows across five AI subject areas. Only the 347 Classical Search & Planning rows are used; the excluded domains are machine learning, reinforcement learning, probabilistic reasoning and logic, and deep learning. Search/planning exercises cover graph search, heuristics and adversarial search, with no established representative coverage of general DSA such as arrays, sorting, hashing, linked lists or dynamic programming. Only preferred responses are used, so the preference labels do not provide independent ground truth for learner outcomes or justify DPO claims. The pinned source reproduced all three local split files exactly. [Dataset card](https://huggingface.co/datasets/NextGenInstitute/socraticDataset1680/blob/f5a0f024d3edc586b214914f2404c0bfe8ed9a70/README.md). Normalized exact overlap checks do not exclude semantic overlap. The tiny pilot cannot establish tutor quality. Human paired blind scoring will assess correctness, misconception identification, hint quality and solution leakage; response length and truncation will be reported. Use validation for adjustments, then assess the untouched test split with identical prompts and generation settings. A fresh checkpoint dsa-tutor-v2 is planned after spend approval.

SDK reference: https://pypi.org/project/goaly-looper/0.1.0b9/

Goaly wiki references supplied by the project owner: https://looper.goaly.ai/wiki/api-session.html, https://looper.goaly.ai/wiki/api-sampling.html, https://looper.goaly.ai/wiki/api-checkpoints.html, https://looper.goaly.ai/wiki/api-errors.html. The wiki was inaccessible during the initial audit; SDK source and docstrings were inspected locally.
