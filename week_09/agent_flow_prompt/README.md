# AgentFlow prompt experiment

Run `06_agentflow_prompt.ipynb` locally. Qwen inference runs on Modal and GPT-4o
scores the saved answers. All Qwen weights remain frozen.

This experiment changes only the four main module instructions relative to
`02_agentflow.ipynb`. The planner focuses on the next missing fact, the executor
returns one tool call, the verifier gives a short evidence-based decision, and the
generator returns a direct answer. These are new locally written prompts, not a
recovered copy of the earlier run reported at approximately 61.8%. The completed run achieved 68.8%, 68.0% and 70.4% accuracy
(mean 69.07%). See [the experiment comparison](../README.md#additional-experiment-simplified-prompts)
for the saved-history analysis and full executor-template comparison.

## Files

Paths are relative to the notebook folder.

| File | Responsibility |
| --- | --- |
| `agent_flow_prompt/__init__.py` | Package description. |
| `agent_flow_prompt/prompts.py` | The four replacement module instructions; unchanged helper instructions and tool metadata are imported from `agent_flow/prompts.py`. |
| `agent_flow_prompt/modal_app.py` | `create_app` registers the notebook's GPU and API secret; `answer_trials` runs the shared inference engine with the replacement prompts. |
| `agent_flow_prompt/results.py` | `prepare_run` records this experiment's settings and actual prompts; shared functions read answers and save grading decisions. |

The package uses `agent_flow/` for the generation engine, interaction loop, tools
and isolated Python execution, and `baseline/` for model loading, grading and JSON
storage. Keep these folders beside `agent_flow_prompt/`. Shared functions accept
the alternate prompts explicitly; their default remains the original AgentFlow
prompt set.

## Running and comparison

The initial configuration matches the completed untrained AgentFlow run:
`A100-80GB`, batch size 32, 125 Bamboogle questions, seeds 42/43/44, at most ten
interaction rounds, planner temperature 0.7, planner output limit 2048 and other
module output limits 512. Model revision, tool descriptions, helper prompts,
OpenAI search, retrieval settings and GPT-4o scoring are unchanged. Live search
results can still vary between runs.

Put `OPENAI_API_KEY` in `week_09/.env` and select the Modal profile in the notebook.
With `RUN_INFERENCE=True`, use an unused `RUN_NAME`. The default is
`qwen7b-agentflow-simplified-prompts-v1`. Set `RUN_INFERENCE=False` to read an
existing result; `RUN_JUDGE=True` scores answers that do not yet have a judgment.
The Modal App is `week09-agentflow-prompt`. The notebook uses its `GPU` parameter
to register the remote function and does not stream cloud logs.

Only two result files are produced under `outputs/<RUN_NAME>/`:

- `manifest.json`: model identity, settings, module/helper prompts, tool metadata
  and grading instructions.
- `sequential_response.json`: trial measurements, questions, reference answers,
  interaction histories, final answers and grading decisions.

Compare the resulting mean accuracy with the saved untrained AgentFlow result
(42.4%) under `outputs/qwen7b-agentflow-paper-prompts-v1/`. This is an additional
prompt experiment; the existing paper-template results remain the main comparison.
