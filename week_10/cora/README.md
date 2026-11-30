# CORA implementation

This package contains the runtime code used by the four notebooks in `week_10`. Run the notebooks with `week_10` as the working directory: local helpers use relative paths such as `data/train_unique.json`, `cora/`, and `outputs/<run_name>/`, with no `root` argument or working-directory switching. Cloud checkpoint paths such as `/checkpoints` are absolute Modal Volume mount points. Editable experiment settings, such as GPU, batch size, run name, and checkpoint Volume, are defined in the notebooks.

## Three source directories

| Directory | Purpose |
| --- | --- |
| [`baseline/`](baseline/) | Loads the base Qwen model and tokenizer. These utilities are shared by direct answering, AgentFlow, and training. |
| [`agent_flow/`](agent_flow/) | Implements the planner, executor, verifier, and final generator workflow, including prompts and the two available tools. |
| [`flow_grpo/`](flow_grpo/) | Trains the planner's LoRA adapter with Flow-GRPO and manages training checkpoints. |

These directories contain implementation code. Dataset files are in [`../data/`](../data/), and local run results are written to `../outputs/<run_name>/`.

## Top-level Python files

| File | Purpose |
| --- | --- |
| [`__init__.py`](__init__.py) | Marks `cora` as a Python package and describes its role. |
| [`data.py`](data.py) | Reads the train, validation, and test datasets; builds model inputs; audits the data; and selects distinct question stems for training batches. |
| [`experiment.py`](experiment.py) | Connects the notebooks to the implementation: prepares inputs, launches Modal work, grades returned answers, saves results, and loads saved results. |
| [`modal_app.py`](modal_app.py) | Defines the Modal environment, GPU jobs, checkpoint Volume mounts, and restricted CPU sandbox for generated Python code. |
| [`evaluation.py`](evaluation.py) | Runs evaluation for the four experiment methods, loads checkpoint adapters when needed, and collects responses and runtime statistics across seeds and batches. |
| [`protocol.py`](protocol.py) | Records dataset statistics, question IDs, settings, and prompts; writes JSON files; and checks whether saved runs can be compared. |
| [`scoring.py`](scoring.py) | Extracts A–D answers, compares them with the answer key, checks response alignment, and summarizes accuracy across seeds. It does not use an LLM judge. |

## `baseline/` files

| File | Purpose |
| --- | --- |
| [`__init__.py`](baseline/__init__.py) | Marks the directory as a Python subpackage. |
| [`config.py`](baseline/config.py) | Defines the shared base model ID: `Qwen/Qwen2.5-7B-Instruct`. Run-specific settings remain in the notebooks. |
| [`inference.py`](baseline/inference.py) | Loads the base model and tokenizer, freezes base-model weights, and trims generated tokens at the end-of-sequence marker. |

## `agent_flow/` files

| File | Purpose |
| --- | --- |
| [`__init__.py`](agent_flow/__init__.py) | Marks the directory as a Python subpackage. |
| [`flow.py`](agent_flow/flow.py) | Runs the planner → executor → tool → verifier loop, maintains history, handles stopping, and requests the final answer. |
| [`inference.py`](agent_flow/inference.py) | Provides the shared `Generator` wrapper for chat formatting, tokenization, batched generation, context-length checks, and token accounting. Direct answering also uses this wrapper. |
| [`prompts.py`](agent_flow/prompts.py) | Stores all seven prompt templates in `PROMPTS`: direct, planner, executor, verifier, generator, base generator, and Python coder. Also defines the tool schemas. |
| [`tools.py`](agent_flow/tools.py) | Implements Base Generator and Python Coder. The former requests a model response; the latter generates restricted Python code and sends it to the sandbox. |

## `flow_grpo/` files

| File | Purpose |
| --- | --- |
| [`__init__.py`](flow_grpo/__init__.py) | Marks the directory as a Python subpackage. |
| [`objective.py`](flow_grpo/objective.py) | Computes normalized advantages within each question's rollout group and the clipped policy loss with a sampled KL penalty. |
| [`policy.py`](flow_grpo/policy.py) | Activates the LoRA adapter for planner calls, computes generated-action log probabilities, and applies planner parameter updates. Other AgentFlow roles use the base model. |
| [`training.py`](flow_grpo/training.py) | Initializes the trainable policy and performs one training step: collects grouped rollouts, assigns answer-correctness rewards, updates the planner, and records timing and GPU statistics. |
| [`run.py`](flow_grpo/run.py) | Runs the full training loop, saves/restores checkpoints and training state, and evaluates the resulting policy. |
| [`parallel_tools.py`](flow_grpo/parallel_tools.py) | Coordinates concurrent tool work and batches helper-model requests during rollout collection. |

## Execution path

The notebook calls `experiment.py`, which launches cloud work through `modal_app.py`. Evaluation runs through `evaluation.py`; Part 2 training runs through `flow_grpo/run.py` before evaluation. Returned answers are graded locally and saved under the run's output directory.

The package reads `train_unique.json` (980 questions, one fixed version per question), `validation.json`, and `test.json` in `week_10/data/`. The original `train.json` is retained for provenance but is not loaded at runtime. Training samples questions without replacement; it no longer selects among option permutations. The package does not depend on the downloaded upstream CORA repository directory. See the [Week 10 README](../README.md) for experiment instructions and dataset attribution.

Directories such as `__pycache__/` and `.ipynb_checkpoints/`, when present, are generated caches or notebook-editor snapshots, not additional source modules.
