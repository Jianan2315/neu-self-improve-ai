"""Four methods share question inputs, scoring and the AgentFlow tool protocol."""
import gc
import time
from pathlib import Path

from .agent_flow.prompts import PROMPTS
from .agent_flow.flow import run_flow
from .agent_flow.inference import Generator
from .flow_grpo.parallel_tools import ConcurrentToolset


def restore_adapter(model, adapter):
    """Reject partial or incompatible adapters before applying any weights."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    expected = get_peft_model_state_dict(model)
    if set(adapter) != set(expected):
        raise ValueError("Checkpoint adapter keys do not match the configured LoRA model.")
    if any(adapter[key].shape != expected[key].shape for key in expected):
        raise ValueError("Checkpoint adapter shapes do not match the configured LoRA model.")
    set_peft_model_state_dict(model, adapter)


def load_checkpoint_policy(path, settings):
    """Load only the user's trusted Week 09/10 training checkpoint format."""
    import torch
    from .flow_grpo.training import load_policy
    path = Path(path)
    # These checkpoints contain optimizer/RNG objects; never use untrusted files.
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved = state["settings"]
    if saved["model_revision"] != settings["model_revision"]:
        raise ValueError("Checkpoint and evaluation use different base-model revisions.")
    steps = len(state["training"]["steps"])
    if steps != saved["training_steps"]:
        raise ValueError(f"Checkpoint is incomplete: {steps}/{saved['training_steps']} updates.")
    model, tokenizer, versions = load_policy(saved)
    restore_adapter(model, state["adapter"])
    provenance = dict(path=str(path), completed_updates=steps,
                      training_settings=saved, training_protocol=state.get("protocol"))
    del state
    model.requires_grad_(False)
    model.eval()
    return model, tokenizer, versions, provenance


def evaluate_trial(model, tokenizer, questions, settings, seed, run_python, method="part2"):
    import torch
    from transformers import set_seed
    from .flow_grpo.policy import PolicyGenerator
    set_seed(seed)
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if method != "direct":
        generate = PolicyGenerator(model, tokenizer, settings["batch_size"],
                                   reuse_identical_requests=settings["reuse_identical_requests"])
        counter = generate.generator
    else:
        generate = counter = Generator(model, tokenizer, settings["batch_size"])
    tools = ConcurrentToolset(generate, settings, run_python)
    answers = []
    for offset in range(0, len(questions), settings["batch_size"]):
        batch = questions[offset:offset + settings["batch_size"]]
        if method == "direct":
            conversations = [[dict(role="system", content=PROMPTS["direct"]),
                              dict(role="user", content=q)] for q in batch]
            generated = generate(conversations, settings["temperature"], settings["max_new_tokens"])
            answers.extend(dict(question=q, response=row["text"],
                                **{k: v for k, v in row.items() if k != "text"})
                           for q, row in zip(batch, generated))
        else:
            answers.extend(run_flow(batch, settings, generate, tools.execute,
                                    execute_tools=tools.execute_many))
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{method}, seed {seed}: {len(answers)}/{len(questions)} answers", flush=True)
    torch.cuda.synchronize()
    return dict(seed=seed, responses=answers, trial_seconds=time.perf_counter() - started,
                generation_seconds=counter.seconds, total_input_tokens=counter.input_tokens,
                total_output_tokens=counter.output_tokens,
                peak_gpu_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3)


def run_evaluation(method, questions, settings, run_python, checkpoint_path=None):
    import torch
    from .baseline.config import MODEL_ID
    from .baseline.inference import load_model
    started = time.perf_counter()
    provenance = None
    if method in ("part1", "part2"):
        model, tokenizer, versions, provenance = load_checkpoint_policy(checkpoint_path, settings)
    else:
        model, tokenizer, versions = load_model(dict(model_id=MODEL_ID, revision=settings["model_revision"]))
    loaded = time.perf_counter()
    outputs = [evaluate_trial(model, tokenizer, questions, settings, seed, run_python, method)
               for seed in settings["seeds"]]
    return dict(method=method, outputs=outputs, checkpoint=provenance, versions=versions,
                gpu=torch.cuda.get_device_name(),
                gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 1024 ** 3,
                model_load_seconds=loaded - started, server_total_seconds=time.perf_counter() - started)
