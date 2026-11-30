"""Record dataset statistics and experiment settings; compare saved protocols.

Local paths are relative to the notebook working directory, week_10.
"""
import json
from pathlib import Path

from .agent_flow.prompts import PROMPTS, TOOLS
from .baseline.config import MODEL_ID
from .scoring import SCORER_VERSION, summary


def validate_settings(settings):
    if settings["tool_names"] != ["Base Generator", "Python Coder"]:
        raise ValueError("This experiment uses exactly Base Generator and Python Coder.")


def make_protocol(audit, examples, settings, split):
    validate_settings(settings)
    return dict(schema="week10-cora-v1", dataset=audit, split=split,
                model_id=MODEL_ID, evaluation_settings=settings,
                question_ids=[row["question_id"] for row in examples],
                scorer=SCORER_VERSION, prompts=PROMPTS, tools=TOOLS)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def compare(run_names):
    """Return four table rows only when all recorded evaluation protocols match."""
    if set(run_names) != {"direct", "agentflow", "part1", "part2"}:
        raise ValueError("The comparison needs all four methods.")
    baseline, rows = None, []
    for method, name in run_names.items():
        directory = Path("outputs") / name
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        output = json.loads((directory / "sequential_response.json").read_text(encoding="utf-8"))
        if manifest["method"] != method or output["method"] != method:
            raise ValueError(f"Wrong method in {directory}")
        protocol = manifest["protocol"]
        if baseline is None:
            baseline = protocol
        elif baseline != protocol:
            raise ValueError(f"Different recorded protocols in {name}; do not combine these runs.")
        if [t["seed"] for t in output["outputs"]] != protocol["evaluation_settings"]["seeds"]:
            raise ValueError(f"Incomplete seeds in {name}")
        for trial in output["outputs"]:
            if [r["question_id"] for r in trial["responses"]] != protocol["question_ids"]:
                raise ValueError(f"Incomplete question coverage in {name}")
        rows.append(dict(method=method, **summary(output)))
    return rows
