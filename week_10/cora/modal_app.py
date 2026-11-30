"""Modal entry points. Importing this module does not launch a cloud run."""
from functools import partial
import modal

cache = modal.Volume.from_name("week09-model-cache", create_if_missing=True)
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.10.0", setup_dockerfile_commands=[
        "RUN test -x /usr/bin/python3.12 && ln -sf /usr/bin/python3.12 /usr/local/bin/python",
        "RUN python --version && python -m pip --version",
    ]).entrypoint([])
    .pip_install("transformers==4.55.4", "accelerate==1.10.1", "peft==0.17.1")
    .env({"HF_HOME": "/cache/huggingface", "TOKENIZERS_PARALLELISM": "false"})
)
if modal.is_local():
    image = image.add_local_python_source("cora")
python_image = modal.Image.debian_slim(python_version="3.12")
app = modal.App("week10-cora")


def run_python(code, sandbox_app=None):
    # Generated code runs without the GPU container's secrets or cache volume.
    wrapper = """import resource
resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 ** 2, 256 * 1024 ** 2))
remaining = 8000
def limited_print(*values, sep=' ', end='\\n'):
    global remaining
    text = sep.join(str(v) for v in values) + end
    if len(text) > remaining:
        raise ValueError('Python output limit exceeded')
    remaining -= len(text)
    print(text, end='')
scope = {'print': limited_print}
exec(CODE, scope)
""".replace("CODE", repr(code))
    sandbox = modal.Sandbox.create("python", "-I", "-c", wrapper, app=sandbox_app or app,
                                   image=python_image, timeout=60, cpu=1, memory=512,
                                   block_network=True)
    try:
        exit_code = sandbox.wait()
        text, error = sandbox.stdout.read(), sandbox.stderr.read()
        if exit_code:
            return {"error": error[-2000:] or "Python calculation exceeded its limits."}
        return {"text": text.strip()}
    except modal.exception.SandboxTimeoutError:
        return {"error": "Python sandbox exceeded its 60-second lifetime; no calculation result is available."}
    finally:
        sandbox.terminate()



def answer_trials(method: str, questions: list[str], settings: dict, source_run: str | None = None):
    from .evaluation import run_evaluation
    path = None
    if method in ("part1", "part2"):
        path = "/source/" + source_run + "/checkpoint.pt"
    result = run_evaluation(method, questions, settings, partial(run_python, sandbox_app=app), path)
    cache.commit()
    return result


def train_and_evaluate(run_name: str, batches: list, settings: dict, questions: list[str],
                       evaluation_settings: dict, protocol: dict, checkpoint_volume: str, resume: bool = False):
    from .flow_grpo.run import run_training
    if settings["initialization"] != "fresh_base_model_lora":
        raise ValueError("Part 2 starts from a fresh base-model LoRA adapter.")
    checkpoints = modal.Volume.from_name(checkpoint_volume)
    return run_training(run_name, batches, settings, questions, evaluation_settings,
                        partial(run_python, sandbox_app=app), checkpoints.commit, protocol, resume)


def create_app(gpu, method, training=False, checkpoint_volume=None):
    """Register only the requested job; the Part 1 volume is never written here."""
    volumes = {"/cache": cache}
    if training:
        volumes["/checkpoints"] = modal.Volume.from_name(checkpoint_volume, create_if_missing=True)
        function = train_and_evaluate
    else:
        if method in ("part1", "part2"):
            volumes["/source"] = modal.Volume.from_name(checkpoint_volume, create_if_missing=False)
        function = answer_trials
    remote = app.function(
        name=function.__name__, image=image, gpu=gpu, cpu=4, memory=65536,
        volumes=volumes, timeout=86400, startup_timeout=1800, scaledown_window=2,
        max_containers=1, retries=0,
    )(function)
    return app, remote
