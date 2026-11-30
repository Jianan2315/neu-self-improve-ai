"""Notebook helpers: local preparation, explicit cloud launch, and saved results.

Run notebooks with week_10 as the working directory.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from .data import audit, evaluation_examples
from .protocol import make_protocol, write_json
from .scoring import grade_output, summary


def prepare(settings, split="test"):
    examples = evaluation_examples(split)
    protocol = make_protocol(audit(), examples, settings, split)
    return dict(examples=examples, protocol=protocol)


def run(method, run_name, prepared, *,
        training=None, batches=None, resume=False, source_run=None, checkpoint_volume=None):
    """Launch billable Modal GPU work using the notebook's prepared inputs."""
    protocol = prepared["protocol"]
    settings = protocol["evaluation_settings"]
    if method not in ("direct", "agentflow", "part1", "part2"):
        raise ValueError("Unknown experiment method.")
    if training is not None:
        if training["rollouts_per_question"] < 2 or training["temperature"] <= 0:
            raise ValueError("GRPO needs at least two sampled rollouts and positive temperature.")
    directory = Path("outputs") / run_name
    manifest_path = directory / "manifest.json"
    manifest = dict(method=method, protocol=protocol, training_settings=training,
                    source_run=source_run, checkpoint_volume=checkpoint_volume)
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(old.get(k) != v for k, v in manifest.items()):
            raise ValueError("Existing run uses different inputs. Choose a new run name.")
        if (directory / "sequential_response.json").exists():
            raise FileExistsError("This run already has results; load them or choose a new run name.")
    manifest["started_at"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)
    # Lazy import: previewing data and saved results requires no Modal or GPU packages.
    from .modal_app import create_app
    app, remote = create_app(settings["gpu"], method, training=training is not None, checkpoint_volume=checkpoint_volume)
    questions = [row["question"] for row in prepared["examples"]]
    with app.run():
        if training is None:
            output = remote.remote(method, questions, settings, source_run)
        else:
            result = remote.remote(run_name, batches, training, questions, settings, protocol, checkpoint_volume, resume)
            write_json(directory / "training_result.json", result["training"])
            output = result["evaluation"]
    output = grade_output(output, prepared["examples"], settings["seeds"])
    write_json(directory / "sequential_response.json", output)
    manifest.update(completed_at=datetime.now(timezone.utc).isoformat(),
                    checkpoint=output.get("checkpoint"), summary=summary(output))
    write_json(manifest_path, manifest)
    print(f"Saved results: {directory / 'sequential_response.json'}")
    return output


def load_result(run_name):
    path = Path("outputs") / run_name / "sequential_response.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
