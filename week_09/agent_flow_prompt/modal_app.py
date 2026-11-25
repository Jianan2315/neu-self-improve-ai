"""Modal entry point for the untrained prompt-variation experiment."""
from functools import partial
import modal
from agent_flow.modal_app import base_image, cache, run_python
from agent_flow.inference import run_trials
from .prompts import PROMPTS

image = base_image
if modal.is_local():
    image = image.add_local_python_source("baseline", "agent_flow", "agent_flow_prompt")
app = modal.App("week09-agentflow-prompt")


def answer_trials(questions: list[str], settings: dict):
    result = run_trials(questions, settings, partial(run_python, sandbox_app=app),
                        prompt_templates=PROMPTS)
    cache.commit()
    return result


def create_app(gpu, tool_secret):
    """Use the GPU selected in the notebook when registering the remote function."""
    remote_function = app.function(
        name="answer_trials", image=image, gpu=gpu, secrets=[tool_secret],
        cpu=4, memory=32768, volumes={"/cache": cache}, timeout=14400,
        startup_timeout=1800, scaledown_window=60, max_containers=1, retries=0,
    )(answer_trials)
    return app, remote_function
