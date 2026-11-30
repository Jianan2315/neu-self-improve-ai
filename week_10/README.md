# Final Project Part 2: CORA with AgentFlow / Flow-GRPO

This is an isolated adaptation of the Week 09 implementation. The planner,
executor, verifier, final generator, planner-only LoRA and Flow-GRPO update
remain. The dataset interface, final-answer format and reward/evaluation scorer
are adapted to CORA Stage I multiple-choice questions. Week 09 is not imported or
modified. This is not a reproduction of CORA's supervised fine-tuning method or
its Stage II trading simulator.

See the [Chinese README](README.zh-CN.md) and [Chinese demo and code walkthrough guide](DEMO.zh-CN.md).

## Completed experiments and findings

All four runs below have saved evaluation results. Each uses the same 210 test
questions and evaluation seeds 42, 43 and 44. The recorded protocols match;
answers were also rescored against the bundled test labels during review.
The three seeds repeat evaluation, not training, and do not represent 630 distinct questions.

| Method / saved run | Correct / 210, seeds 42 / 43 / 44 | Mean accuracy | Sample SD (pp) | Invalid answers / 630 |
| --- | --- | --- | --- | --- |
| [Direct](outputs/cora-direct-v1/sequential_response.json) | 175 / 169 / 166 | 80.95% | 2.18 | 4 |
| [Untrained AgentFlow](outputs/cora-agentflow-v1/sequential_response.json) | 155 / 156 / 154 | 73.81% | 0.48 | 3 |
| [Part 1 checkpoint](outputs/cora-part1-checkpoint-v1/sequential_response.json) | 148 / 160 / 156 | 73.65% | 2.91 | 0 |
| [CORA checkpoint](outputs/cora-flow-grpo-v1/sequential_response.json) | 151 / 153 / 150 | 72.06% | 0.73 | 6 |

Direct inference performed best under this configuration. Untrained AgentFlow
was 7.14 percentage points below direct inference. The Part 1 checkpoint was
0.16 points below untrained AgentFlow; the CORA checkpoint was 1.75 points below
untrained AgentFlow and 1.59 points below Part 1. These runs do not demonstrate
an accuracy improvement from AgentFlow or task-specific Flow-GRPO training.
Similar Part 1/Part 2 scores alone do not establish a learned transfer benefit
when neither exceeds untrained AgentFlow. The SD describes evaluation-seed
variation, not statistical significance or a confidence interval.

The [training record](outputs/cora-flow-grpo-v1/training_result.json) contains
10 completed optimizer updates on 320 distinct training questions, with 8
trajectories per question (2,560 trajectories). Every update records a nonzero
gradient norm and LoRA parameter-change norm. Batch mean rewards range from
0.66797 to 0.82813 without a sustained upward trend. Each update uses different
questions, so these batch rewards are not a fixed-set learning curve.

Completion does not mean every tool interaction succeeded. Counting trajectory
results with an explicit `error` field gives 190/858 error turns for untrained
AgentFlow, 194/821 for Part 1, and 155/787 for Part 2. Most are rejected command
formats or invalid generated Python. Part 2 includes one handled 60-second
sandbox timeout. These are interaction counts, not incorrect-answer counts;
they identify a reliability limitation, not a proven sole cause of lower accuracy.
The sandbox timeout handling was changed before Part 2 completed; recorded
protocol equality does not guarantee identical runtime source across runs.

| Method | Recorded training-update time | Recorded evaluation time, all three seeds |
| --- | --- | --- |
| Direct | No training | 151.61 s (2.53 min) |
| Untrained AgentFlow | No training | 3,886.45 s (64.77 min) |
| Part 1 checkpoint | No new training | 3,693.63 s (61.56 min) |
| CORA checkpoint | 7,729.00 s (128.82 min) | 3,881.55 s (64.69 min) |

Training time sums `steps[].server_total_seconds`; evaluation time sums
`outputs[].trial_seconds`. These cover the recorded completed work, not total
wall-clock time or billing: startup, loading, checkpoint I/O outside the timed
sections, and failed attempts are not fully included.

The [assignment](https://app.notion.com/p/Week-9-Final-Project-41ae55cb6aa780bd8293c1c7787238d5)
requests a new dataset, a new trained checkpoint, four evaluation comparisons,
and a repository plus demo/code walkthrough. The saved evidence covers the
training and comparison steps. The broader goal of demonstrating improved
reasoning remains unsupported by these CORA results; completion is not a claim
of instructor acceptance. The demo guide separates saved-result replay,
training evidence, code explanation, and any separately requested live inference.

## Four required experiments

| Notebook | Method | Planner weights |
| --- | --- | --- |
| `01_cora_direct.ipynb` | Qwen2.5-7B-Instruct direct answering | Frozen base; no AgentFlow |
| `02_cora_agentflow.ipynb` | Untrained AgentFlow | Frozen base |
| `03_cora_part1_checkpoint.ipynb` | AgentFlow with the Part 1 checkpoint | Existing Week 09 LoRA |
| `04_cora_flow_grpo.ipynb` | Train on CORA, then evaluate | Fresh base + new CORA LoRA |

All three AgentFlow methods expose exactly **Base Generator** and **Python Coder**.
Base Generator calls the same Qwen model with a helper prompt. Python Coder asks
Qwen for self-contained arithmetic code and runs it in an isolated Modal CPU
sandbox. No search or external judge API is used; no OpenAI key is needed.
The sandbox lifetime limit is 60 seconds; a sandbox timeout is returned as a
tool error so AgentFlow can continue. The existing arithmetic restrictions and
five-second CPU limit remain. Network
access is blocked for generated code, following the
[Modal sandbox API](https://modal.com/docs/guide/sandbox-networking).

The original Week 09 planner/verifier prompts and helper prompts are retained.
The planner's generic instructions still mention retrieval examples, but only
the two enabled tools appear in its toolbox; other names are rejected. The
executor prompt now matches the single `query` argument. The final generator
must end with `Final Answer: X`. These adaptations are identical across the
three AgentFlow methods, including the old checkpoint evaluation. The Part 1
adapter was trained with a different toolbox/task; its CORA result measures
transfer under this changed interface.

## Dataset and evaluation protocol

The data is bundled in `data/`. The original `train.json`, `validation.json`,
and `test.json` were copied byte-for-byte from the supplied checkout of the [CORA author repository](https://github.com/Lauchlan-Pan/CORA-Learning-to-trade-like-an-expert).
The upstream copyright notice and MIT license are preserved in [data/LICENSE](data/LICENSE).

| Local file | Upstream file | JSON key |
| --- | --- | --- |
| [data/train.json](data/train.json) (preserved original) | `training/training.json` | `training_mcqs` |
| [data/train_unique.json](data/train_unique.json) (used at runtime) | Locally deduplicated from `train.json` | `training_mcqs` |
| [data/validation.json](data/validation.json) | `training/validation.json` | `validation_mcqs` |
| [data/test.json](data/test.json) | `evaluation/stage_I/testing.json` | `test_mcqs` |

Include `data/` with the assignment. The original downloaded directory
`CORA-Learning-to-trade-like-an-expert-main/` is not a runtime dependency and is
excluded from Git; it can be removed. No upstream training scripts, evaluation
scripts, or Stage II files are required by these notebooks. The local paper PDF
is reading material, not a runtime dependency: [CORA paper](https://arxiv.org/abs/2604.16862).

The supplied files contain **23,520 training rows = 980 question stems × 24 option
permutations**, 210 validation rows, and 210 test rows. Counts in the author's
README/metadata differ. Runtime training uses **`train_unique.json`: 980 rows,
one per question stem**. It retains the first complete record in source order
for each question after casefold and whitespace normalization; IDs, option order,
answer labels, and annotations are unchanged. The original `train.json` is preserved
and is not loaded during notebook preparation or training. The derived file records
the source filename, row counts, and deduplication rule in its metadata.
It records exact normalized question-stem overlap between splits. Offline tests
verify that the bundled splits are disjoint and their records have valid fields;
these fixed-data checks are not repeated during notebook runs. This does not
prove absence of semantic overlap or base-model pretraining exposure.

Model inputs include only the question, four options, instrument, timeframe and
as-of date. Training-only reasoning annotations (`contextualize`, `organize`,
`reason`, `act_plan`) and the answer label are excluded from model prompts. The
label is used only after generation for reward/scoring. The closed toolbox
prevents live retrieval of later prices or public answers; it cannot rule out
knowledge already present in Qwen.

Default final evaluation: the entire **test split (210 questions)**, seeds
42/43/44, same pinned Qwen revision and same settings across all four notebooks.
The final answer scorer is deterministic: last explicitly marked `Final Answer:`
with one A-D letter; `Answer:`, `The correct answer is`, or a bare letter are also
accepted. Ambiguous/invalid output receives zero. It does not pick arbitrary
letters from prose. The same scorer supplies binary training rewards. Report
mean accuracy and sample standard deviation across the three seed accuracies,
plus invalid-answer counts. There is no live trading or profit metric here.

Use validation (with separate run names) for development. Keep the test protocol
fixed for the final four-way comparison. Evaluation always uses the complete selected split (210 questions). The comparison helper rejects
mismatched question IDs, seeds, dataset statistics, prompts, tools or settings.
It does not detect source-code edits or data-content changes that leave these recorded fields unchanged.

## Defaults and initialization

Each notebook defines its own editable `SETTINGS` dictionary (GPU, batch size,
interaction turns, token budgets and seeds) in its configuration cell. Notebook
03 also defines `PART1_VOLUME` and `SOURCE_RUN`; notebook 04 defines `PART2_VOLUME`
and the full `TRAINING` dictionary. All prompts are defined in `cora/agent_flow/prompts.py` under `PROMPTS`,
including `PROMPTS["direct"]`. Experiment records store them in `protocol.prompts`. These defaults are local choices, not extra assignment requirements:

- One H200; evaluation batch size 32; at most 10 AgentFlow interaction turns.
- 10 training parameter updates; 32 distinct original training questions/update;
  8 trajectories/question; at most 3 interaction turns/trajectory.
- Sample 320 questions without replacement from the 980 records in
  `train_unique.json`. Each question already has one fixed option order; training
  performs no grouping or random permutation selection. The sampler rejects
  configurations requesting more than 980 distinct questions.
- Planner-only LoRA rank 16, alpha 32, learning rate 1e-6; Flow-GRPO KL coefficient
  0.001 and clipping epsilon 0.2. Other roles use the frozen base with LoRA disabled.
- Each parameter update follows collection of all 256 trajectories and gradient
  accumulation. No parameters change during that update's rollout collection.
- Part 2 starts from a **fresh LoRA adapter on the base model**, not from Part 1.
  The assignment requires a new trained checkpoint but does not specify this
  initialization; it is documented here as an experiment choice.

Direct generation uses temperature 0.7. AgentFlow uses 0.7 for the planner and
greedy executor/verifier/helpers/final generator, retaining the Week 09 role
policy. Total token budgets differ because AgentFlow performs multiple calls;
this is not a compute-matched comparison.

## Running

1. Run notebooks with `week_10` as the working directory. Edit `RUN_NAME` directly
   in each notebook; update `COMPARISON_RUNS` in notebook 04 to match notebooks 01–03.
   Install local requirements in the notebook kernel with
   `%pip install -r requirements.txt` when its working directory is `week_10`.
   Authenticate Modal with the same account/workspace used in Week 09. GPU
   dependencies are installed by the remote image, not on the local computer.
2. Run the data/configuration cells to inspect counts and inputs. All launch
   switches in the saved notebooks are currently **True** after the completed runs;
   notebook 04 also has `RESUME_TRAINING=True`. For results-only review, set
   `RUN_EVALUATION=False` / `RUN_TRAINING=False` before executing cells and skip
   launch cells. Configuration/data preview cells do not launch GPU work. The launch
   cell reuses `prepared` and, in notebook 04, `batches` from the preview cells.
   Rerun the preparation cells after changing data or settings.
3. Set `RUN_EVALUATION=True` in notebooks 01–03 when ready to run each evaluation.
4. In notebook 04 set `RUN_TRAINING=True`. This trains, saves the checkpoint
   after every completed update, and evaluates the trained planner on all three
   seeds. `RESUME_TRAINING=True` resumes the same cloud run after interruption,
   including completed evaluation seeds. Keep its code, settings and inputs fixed.
5. The last cell of notebook 04 displays the four-way comparison once all four
   local results exist. Use new run names for changed settings. Restart the
   kernel after editing imported Python modules.

Part 1 source: Modal volume `week09-flow-grpo-checkpoints`, path
`qwen7b-flow-grpo-10steps-h200-v2/checkpoint.pt`. This is the existing full
training checkpoint format, not an arbitrary Hugging Face adapter directory.
The loader checks completion, base revision, adapter keys and shapes and records
the source path and training settings. It does not compute a checkpoint hash,
train, or write to that source volume. The saved Part 1 evaluation records a
successfully loaded ten-update checkpoint; future cloud availability still
depends on the source volume. Only load your own trusted checkpoints (`torch.load` needs the
optimizer/RNG-capable format).

Part 2 checkpoints use the separate `week10-cora-checkpoints` volume. A fresh run
refuses an existing cloud directory. If the first launch failed before the first
checkpoint was saved, use a new run name. Do not launch the same run concurrently.
For evaluation-only reuse of a completed Part 2 checkpoint, call
`experiment.run(..., method="part2", source_run="<training-run>", checkpoint_volume="<volume>")` under a new
local run name without the `training` argument.

Each local run writes `outputs/<run>/manifest.json` and
`sequential_response.json`; Part 2 also writes `training_result.json`. The
manifest records dataset statistics, question IDs, settings, prompts and checkpoint provenance.
Evaluation answers are never synthesized as placeholders. Non-training runs
return results at completion; a failed such run must be rerun. Training persists
state remotely after each update and each completed evaluation seed.

## Code map and local verification

- `cora/data.py`: source parsing, inference field whitelist, sampling and audit.
- `cora/agent_flow/`: four-module loop, prompts, two tools and Qwen generation.
- `cora/flow_grpo/`: planner LoRA, existing objective/update, persistent training.
- `cora/evaluation.py`: direct/untrained/old/new checkpoint inference.
- `cora/scoring.py`: shared MCQ reward and evaluation scorer.
- `cora/experiment.py`, `protocol.py`, `modal_app.py`: notebook orchestration,
  comparable manifests, Modal runtime and Python sandbox.

From `week_10`, run `python -m unittest discover -s tests -v` for offline tests.
These inspect the supplied data and use simulated generator/checkpoint responses
for routing and compatibility checks. They do not validate a real GPU update,
the existing cloud checkpoint, or final model accuracy. The completed-run
findings above come from saved real experiment outputs, separately from these
offline checks. The latest local test run passed 19 tests, including simulated
sandbox timeout recovery.

Notebook launch cells do not stream Modal logs or progress animations. Inspect logs in the Modal dashboard; the local runner only prints the saved-result path on completion. Detailed answers remain in the result JSON files.
