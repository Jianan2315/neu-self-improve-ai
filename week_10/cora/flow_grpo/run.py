"""Persistent multi-step training, latest checkpoint, and trained-planner evaluation."""
import gc
import os
from pathlib import Path
import random

import numpy as np
import torch
from peft import get_peft_model_state_dict
from cora.evaluation import evaluate_trial, restore_adapter
from .parallel_tools import ConcurrentToolset
from .training import load_policy, train_step


def save_checkpoint(path, state, model, optimizer, commit):
    """Replace the latest complete checkpoint; keep weights and history together."""
    payload = dict(state, adapter={k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()},
                   optimizer=optimizer.state_dict(),
                   rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                            torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()))
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    commit()


def run_training(run_name, batches, settings, benchmark_questions, evaluation_settings,
                 run_python, commit, protocol, resume=False):
    """Train sequential updates with one model/optimizer, then evaluate three seeds."""
    directory = Path("/checkpoints") / run_name
    checkpoint_path = directory / "checkpoint.pt"
    if resume:
        # This file is produced by this training program, not an external checkpoint.
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if (state["settings"] != settings or state["evaluation_settings"] != evaluation_settings
                or state.get("protocol") != protocol or state["batches"] != batches):
            raise ValueError("Resume with the saved training and evaluation settings.")
        if state["benchmark_questions"] != benchmark_questions:
            raise ValueError("Resume with the same benchmark questions.")
        batches = state["batches"]
    else:
        directory.mkdir(parents=True, exist_ok=False)
        state = dict(protocol=protocol, settings=settings, evaluation_settings=evaluation_settings, batches=batches,
                     benchmark_questions=benchmark_questions,
                     training=dict(steps=[]), evaluation=dict(method="part2", outputs=[]))

    model_state = load_policy(settings)
    model, tokenizer, versions = model_state
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=settings["learning_rate"], weight_decay=0.0)
    if resume:
        restore_adapter(model, state.pop("adapter"))
        optimizer.load_state_dict(state.pop("optimizer"))
        rng = state.pop("rng")
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state_all(rng["cuda"])
        print(f"Resumed after {len(state['training']['steps'])} completed updates", flush=True)

    if not resume:
        save_checkpoint(checkpoint_path, state, model, optimizer, commit)

    hardware = dict(gpu=torch.cuda.get_device_name(),
                    gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 1024 ** 3,
                    versions=versions)
    state["training"].update(hardware)
    state["evaluation"].update(hardware)
    for step in range(len(state["training"]["steps"]), settings["training_steps"]):
        print(f"Training update {step + 1}/{settings['training_steps']}", flush=True)
        output = train_step(batches[step], settings, run_python, toolset_class=ConcurrentToolset,
                            model_state=model_state, optimizer=optimizer)
        for key in hardware:
            output.pop(key)
        state["training"]["steps"].append(dict(step=step + 1, **output))
        save_checkpoint(checkpoint_path, state, model, optimizer, commit)
        print(f"Saved checkpoint after update {step + 1}", flush=True)

    # Evaluation does not need AdamW's GPU buffers. Keep them on CPU in checkpoints.
    for parameter_state in optimizer.state.values():
        for name, value in parameter_state.items():
            if isinstance(value, torch.Tensor):
                parameter_state[name] = value.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    for seed in evaluation_settings["seeds"][len(state["evaluation"]["outputs"]):]:
        trial = evaluate_trial(model, tokenizer, benchmark_questions, evaluation_settings, seed, run_python)
        state["evaluation"]["outputs"].append(trial)
        save_checkpoint(checkpoint_path, state, model, optimizer, commit)
        print(f"Saved evaluation seed {seed}", flush=True)
    state["evaluation"]["checkpoint"] = dict(
        path=str(checkpoint_path),
        completed_updates=len(state["training"]["steps"]), training_settings=settings,
        training_protocol=protocol)
    return dict(training=state["training"], evaluation=state["evaluation"])
