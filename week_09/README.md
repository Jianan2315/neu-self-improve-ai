# Week 09 — Bamboogle experiments

Local Jupyter notebooks launch inference or training on Modal and save results locally.

| Notebook | Experiment | Implementation |
| --- | --- | --- |
| [01_qwen7b_baseline.ipynb](01_qwen7b_baseline.ipynb) | Direct Qwen2.5-7B-Instruct answers | [baseline/](baseline/README.md) |
| [02_agentflow.ipynb](02_agentflow.ipynb) | AgentFlow with an untrained planner | [agent_flow/](agent_flow/README.md) |
| [05_agentflow_flow_grpo.ipynb](05_agentflow_flow_grpo.ipynb) | Ten Flow-GRPO updates, followed by Bamboogle evaluation | [flow_grpo/](flow_grpo/README.md) |
| [06_agentflow_prompt.ipynb](06_agentflow_prompt.ipynb) | Untrained AgentFlow with simplified prompts | [agent_flow_prompt/](agent_flow_prompt/README.md) |

## Completed experiment results

Each method answered the same 125 questions once for each seed (42, 43, 44),
producing 375 answers. All were graded with `gpt-4o-2024-08-06`, the same
Appendix E.3-based instructions and reference answers. SD is the sample standard
deviation across the three trial accuracies, in percentage points (pp).

| Method | Correct answers, seeds 42 / 43 / 44 (each out of 125) | Our accuracy, mean ± SD | Paper accuracy | Difference |
| --- | --- | --- | --- | --- |
| Direct answering | 44 / 49 / 48 | 37.6% ± 2.1 | 12.0% | +25.6 pp |
| AgentFlow, untrained planner, adapted paper prompts | 49 / 59 / 51 | 42.4% ± 4.2 | 58.4% | −16.0 pp |
| AgentFlow with Flow-GRPO, 10 updates | 61 / 57 / 53 | 45.6% ± 3.2 | 69.6% | −24.0 pp |

Paper values come from [Table 1](https://arxiv.org/html/2510.05592v2#S4.T1).
Corresponding saved runs, relative to this directory:

- `outputs/qwen7b-direct-paper-judge-v1/`
- `outputs/qwen7b-agentflow-paper-prompts-v1/`
- `outputs/qwen7b-flow-grpo-10steps-h200-v2/`

Untrained AgentFlow exceeded direct answering by **4.8 pp**. Training increased
mean accuracy by **3.2 pp**, or 12 additional correct answers across 375 responses;
seeds 42 and 44 improved, while seed 43 declined. The ordering matches the paper,
but its absolute accuracies and 11.2 pp training gain were not reproduced.
Hardware, scheduling and live search also differed between runs, so this is not
a fully controlled comparison of learned weights alone.

## Differences from the paper and author code

### Prompts and tool interfaces

Our AgentFlow prompts are adaptations of Appendix E, not verbatim templates.
The executor interface was narrowed to simplify local parsing and dispatch:

| Aspect | Paper template / author implementation | Our implementation |
| --- | --- | --- |
| Context placement | Context appears within the executor prompt template. | Instructions are a system message; context is a separate user message. |
| Tool calls per executor response | Template permits at least one call. | Exactly one assignment to `execution`; additional statements are rejected. |
| Query format | Template demonstrates string and list queries; actual support depends on the selected tool. | Only a nonempty string `query` is accepted. |
| Second executor example | A list-valued `query`. | A Web Search call containing both `query` and `url`. |
| Wikipedia Search inputs | `query`; its implementation obtains page URLs internally. | `query` only. |
| Web Search inputs | `query` and `url`. | `query` and `url`. |

The URL requirement for Web Search was **not introduced by our adaptation**.
Our change was placing a URL-bearing example in the shared executor prompt.
A Wikipedia URL still belongs to a Web Search call when reading a specified page;
it does not make `url` a valid argument for Wikipedia Search.

The single-call and string-only restrictions were local implementation choices,
not requirements of the paper, the assignment or a demonstrated GPU limitation.
The public author repository provides inference, training and benchmark code;
we could have used it as a reference while retaining a small local implementation.
The assignment's suggestion to build from scratch did not require these interface
changes. The missing verification was whether adapted prompts reliably produced
commands accepted by our narrower parser.

Sources: [paper Appendix E](https://arxiv.org/html/2510.05592v2),
[author executor](https://github.com/lupantech/AgentFlow/blob/main/agentflow/agentflow/models/executor.py),
[Wikipedia Search](https://github.com/lupantech/AgentFlow/blob/main/agentflow/agentflow/tools/wikipedia_search/tool.py),
[Web Search](https://github.com/lupantech/AgentFlow/blob/main/agentflow/agentflow/tools/web_search/tool.py).

### Other differences affecting the comparison

- **Direct answering:** our prompt is “Answer the factual question using your own
  knowledge. You may reason briefly, then give a concise final answer.” We use
  temperature 0.7 and a 512-token limit. The author's exact direct-answer prompt
  and complete generation settings have not been verified. These are plausible
  contributors to the **37.6% versus 12.0%** gap, not established causes. AgentFlow
  tool errors cannot explain this baseline gap because direct answering uses no tools.
- **Search and generation:** OpenAI web search with `gpt-5.4-mini` replaces the
  Gemini-based Google Search tool. Retrieved evidence can differ. Our tool
  descriptions, helper prompts and 512-token executor/verifier/final-answer limits
  also include local choices; see [implementation details](agent_flow/README.md#paper-settings-and-implementation-choices).
- **Training scale:** we completed 10 updates on one H200, with 32 questions and
  eight trajectories per question per update: 320 distinct questions and 2,560
  trajectories. Each batch contained 16 Search-R1 and 16 DeepMath questions.
  The update budget and equal dataset mixture are local choices; the paper reports
  eight A100 GPUs. These training differences cannot explain the untrained score gap.
- **LoRA:** the assignment requires LoRA; we train only the planner's rank-16
  adapter and keep the base weights frozen. The author's current public
  [training configuration](https://github.com/lupantech/AgentFlow/blob/main/train/config.yaml)
  does not enable LoRA. It inherits verl's configuration, whose
  [v0.5.0 default is `lora_rank: 0`](https://github.com/volcengine/verl/blob/v0.5.0/verl/trainer/config/ppo_trainer.yaml).
  Thus the public default trains the planner without LoRA; the framework supports
  LoRA, but compatibility with the author's full workflow would need verification.
  This establishes a public-configuration difference, not the exact settings of
  every paper experiment. LoRA does not require rewriting tool interfaces or prompts.

## Additional experiment: simplified prompts

Run: `outputs/qwen7b-agentflow-simplified-prompts-v1/`. All Qwen weights remained
frozen; the four main module prompts were replaced.

| Untrained AgentFlow variant | Seed 42 | Seed 43 | Seed 44 | Mean accuracy ± SD |
| --- | --- | --- | --- | --- |
| Paper-template adaptation | 49/125 (39.2%) | 59/125 (47.2%) | 51/125 (40.8%) | 42.40% ± 4.23 pp |
| Simplified prompts | 86/125 (68.8%) | 85/125 (68.0%) | 88/125 (70.4%) | 69.07% ± 1.22 pp |

The simplified prompts produced **100 additional correct answers**, a **26.67 pp**
gain. Saved protocols match on model revision, generation settings, seeds, tool
metadata, helper prompts, search backend and grading. Only the four main prompts
and method label differ. Live search was not fixed; Modal allocated A100-SXM4
and A100 PCIe GPUs respectively.

| Module | Paper-template adaptation | Simplified version |
| --- | --- | --- |
| Planner | Explain tool choice, then provide context, sub-goal and tool name. | Focus on the next missing fact, reuse established facts and change unsuccessful actions. |
| Executor | Construction rules and two examples, including a URL-bearing Web Search call. | Return one call; add a URL only for Web Search, taken from context. |
| Verifier | Review completeness, ambiguity and contradictions. | Distinguish evidence from commands and errors; stop when evidence suffices. |
| Answer generator | Summarize the process, then answer. | Give the requested fact directly. |

### Main observed failure: executor arguments rejected before tool execution

| Measurement across 375 answers | Paper-template adaptation | Simplified prompts |
| --- | --- | --- |
| Rejected planner outputs | 57 | 0 |
| Rejected executor commands | 1,369 | 0 |
| Mean interaction rounds per answer | 6.11 | 2.18 |
| Answers ending at the ten-round limit | 189 | 13 |

The 1,369 rejected executor commands affected 173 of 375 answers:
**1,350 supplied `url` to Wikipedia Search**, 17 supplied it to OpenAI Search,
and two supplied `url=None` to Web Search. These are command counts, not distinct
questions. Our parser rejected them before search execution, so those steps
provided no retrieved evidence. The simplified run eliminated these parsing
failures, although other tool errors, such as unavailable webpages, remained.

This locates the main observed failure at the **executor-to-tool interface**.
The shared URL-bearing example may have encouraged inappropriate arguments for
other tools, but this mechanism has not been isolated experimentally. Both runs
used the same parser and restrictions; the simplified prompts worked better with
that interface. We have not tested whether restoring list queries or multiple
calls would improve accuracy.

All four prompts changed together. The results therefore do not establish that
the executor alone explains the gain, that longer prompts are inherently worse,
or that prompting generally outperforms RL. In particular, **42.4% measures our
adapted implementation with frequent call failures, not the author's unchanged
implementation**. The evidence supports an adaptation/compatibility problem;
it does not demonstrate a defect in the paper or its reported results.

### Executor templates used in the two runs

These are the complete executor system instructions copied from the saved run
manifests. Both runs additionally supply the same user-message context fields:
`Query`, `Relevant Data`, `Sub-Goal`, `Tool Name` and `Toolbox Metadata`. The first
version is our Appendix E.1.2 adaptation, not an unchanged quotation of the paper.

**Paper-template adaptation — `agent_flow/prompts.py`**

```text
Task: Generate a precise command to execute the selected tool.

Instructions:
1. Analyze the tool's required parameters from its metadata.
2. Construct valid Python code that addresses the sub-goal using the provided context and data.
3. The command must include exactly one call to tool.execute().
4. The tool.execute() call must be assigned to a variable named execution.
5. Use exact numbers, strings, and parameters in the tool.execute() call based on the context.

Interface requirements:
Use literal keyword arguments only. query must be one string, not a list.
Web Search also requires url as a string. Do not include other Python statements.

Output Format: Present your response in the following structured format. Do not include any extra text or explanations.
Example 1:
Generated Command:
execution = tool.execute(query="Isaac has 100 toys and Masa has 20 toys. How many toys do they have together?")
Example 2 (Web Search):
Generated Command:
execution = tool.execute(query="What is the mass of the Moon?", url="https://en.wikipedia.org/wiki/Moon")
```

**Simplified version — `agent_flow_prompt/prompts.py`**

```text
Translate the Sub-Goal and Relevant Data into one call to the selected tool.
Make the query self-contained; include the necessary names, dates and numbers.
Follow the tool metadata. Use literal keyword arguments only.
Return only:
execution = tool.execute(query="...")
For Web Search, also include url="..." using a URL supplied in the context.
Do not add explanations, other statements, imports or a list-valued query.
```

## Running and saved files

1. Open a notebook locally with this directory as the Jupyter working directory
   and an authenticated Modal client.
2. Put `OPENAI_API_KEY` in `.env` beside the notebooks. AgentFlow uses Responses,
   Embeddings and Chat Completions; see [API setup](agent_flow/README.md#running).
   `.env` is excluded from Git.
3. For notebooks 01, 02 and 06, use `RUN_INFERENCE=True` and an unused `RUN_NAME`
   for new answers. Use `RUN_INFERENCE=False` to read existing answers and
   `RUN_JUDGE=True` to score them. For notebook 05, use `RUN_TRAINING`; checkpoint
   and resume settings are described in [the training guide](flow_grpo/README.md#full-run).

All paths below are relative to this directory.

| Path | Contents |
| --- | --- |
| `bamboogle.json` | 125 questions, identifiers and reference answers, converted from `week_08/modal/Bamboogle Prerelease.xlsx` (Sheet1, columns A and E/F). |
| `outputs/<RUN_NAME>/manifest.json` | Settings, model identity/revision, prompts and tool descriptions. |
| `outputs/<RUN_NAME>/sequential_response.json` | Three trials, each with its seed, measurements, questions, reference answers, generated answers and grading decisions. AgentFlow also includes interaction histories; shared GPU information and overall timings are outside the trials. |
| `outputs/<RUN_NAME>/training_result.json` | Flow-GRPO training settings, update metrics and checkpoint information. |

Grading saves each decision in the answer's `judge` field in
`sequential_response.json`; the notebook calculates accuracy from those decisions
and skips answers already graded. No separate prediction or summary files are needed.

`RUN_NAME` identifies the local result directory, not the Modal App. For another
inference run, choose an unused name or remove the previous result directory.
A failed inference can leave its directory and manifest behind. Baseline regrading
without new inference is described in [baseline/README.md](baseline/README.md#regrading-saved-answers).
