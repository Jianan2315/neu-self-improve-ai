"""Collect CORA trajectories, score final options, and update the planner once."""
import gc
import time
import torch
from peft import LoraConfig, get_peft_model
from transformers import set_seed
from cora.baseline.config import MODEL_ID
from cora.baseline.inference import load_model
from cora.scoring import score
from cora.agent_flow.flow import run_flow
from cora.agent_flow.tools import Toolset
from .policy import PolicyGenerator, update_planner


def judge_rewards(questions, answers, settings, progress=print):
    """Score labels locally; no judge model and no paid grading requests."""
    rewards = torch.zeros(len(questions), settings["rollouts_per_question"])
    for q, question in enumerate(questions):
        for r, answer in enumerate(answers[q]):
            verdict = score(answer["response"], question["reference_answers"][0])
            answer["judge"] = verdict
            answer["reward"] = int(verdict["correct"])
            rewards[q, r] = answer["reward"]
    progress(f"Training rewards: {rewards.numel()}/{rewards.numel()}")
    return rewards


def load_policy(settings):
    """Initialize one base model and planner adapter for a training session."""
    from importlib.metadata import version

    set_seed(settings["seed"])
    base, tokenizer, versions = load_model(dict(model_id=MODEL_ID, revision=settings["model_revision"]))
    model = get_peft_model(base, LoraConfig(
        r=settings["lora_rank"], lora_alpha=settings["lora_alpha"], lora_dropout=0.0,
        task_type="CAUSAL_LM", target_modules=settings["lora_target_modules"],
    )).eval()
    versions["peft"] = version("peft")
    return model, tokenizer, versions


def train_step(questions, settings, run_python, toolset_class=Toolset,
               model_state=None, optimizer=None):
    started = time.perf_counter()
    stages = []

    def begin(label):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        print(f"Starting: {label}", flush=True)
        return time.perf_counter()

    def end(label, start):
        torch.cuda.synchronize()
        stages.append(dict(stage=label, seconds=time.perf_counter() - start,
                           peak_gpu_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3))
        print(f"Finished {label}: {stages[-1]['seconds']:.1f}s; "
              f"peak reserved {stages[-1]['peak_gpu_reserved_gib']:.2f} GiB", flush=True)

    if model_state is None:
        phase = begin("model_load")
        model_state = load_policy(settings)
        end("model_load", phase)
    model, tokenizer, versions = model_state

    phase = begin("rollout")
    count = settings["rollouts_per_question"]
    samples = [[[] for _ in range(count)] for _ in questions]
    answers = [[None for _ in range(count)] for _ in questions]
    tasks = [(q, r) for q in range(len(questions)) for r in range(count)]
    generate = PolicyGenerator(model, tokenizer, settings["rollout_batch_size"],
                               reuse_identical_requests=settings.get("reuse_identical_requests", False))
    tools = toolset_class(generate, settings, run_python)
    execute_tools = getattr(tools, "execute_many", None)
    for offset in range(0, len(tasks), settings["rollout_batch_size"]):
        batch = tasks[offset:offset + settings["rollout_batch_size"]]

        def record_planner(index, generated):
            q, r = batch[index]
            samples[q][r].append({key: generated[key] for key in ("prompt_ids", "action_ids")})

        states = run_flow([questions[q]["question"] for q, _ in batch], settings,
                          generate, tools.execute, record_planner=record_planner,
                          execute_tools=execute_tools)
        for (q, r), state in zip(batch, states):
            answers[q][r] = dict(response=state["response"], turns=len(state["trajectory"]),
                                 stop_reason=state["stop_reason"], finish_reason=state["finish_reason"])
        del states
        # Histories and token IDs stay on CPU; no generation cache is kept.
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Collected trajectories: {offset + len(batch)}/{len(tasks)}", flush=True)
    end("rollout", phase)
    if execute_tools is not None:
        stages[-1]["qwen_generation_seconds"] = generate.generator.seconds
    if settings.get("reuse_identical_requests", False):
        stages[-1]["qwen_requests_reused"] = generate.reused_requests

    phase = begin("reward_judging")
    rewards = judge_rewards(questions, answers, settings,
                            progress=lambda message: print(message, flush=True))
    end("reward_judging", phase)

    phase = begin("parameter_update")
    metrics = update_planner(model, samples, rewards, settings,
                             progress=lambda message: print(message, flush=True), optimizer=optimizer)
    end("parameter_update", phase)
    metrics["mean_training_reward"] = float(rewards.mean())
    return dict(gpu=torch.cuda.get_device_name(),
                gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 1024 ** 3,
                versions=versions, stages=stages,
                server_total_seconds=time.perf_counter() - started,
                peak_gpu_reserved_gib=max(s["peak_gpu_reserved_gib"] for s in stages),
                update=metrics,
                questions=[dict(question, rollouts=group) for question, group in zip(questions, answers)])
