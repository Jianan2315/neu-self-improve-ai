"""Read the supplied CORA release without exposing solution annotations to agents.

Data paths are relative to the notebook working directory, week_10.
"""
import json
import random
import re
from pathlib import Path

FILES = {
    "train": ("data/train_unique.json", "training_mcqs"),
    "validation": ("data/validation.json", "validation_mcqs"),
    "test": ("data/test.json", "test_mcqs"),
}
ANSWER_INSTRUCTION = "Select exactly one option. End with Final Answer: A, B, C, or D."


def normalize(text):
    return " ".join(text.casefold().split())


def choice_text(choice):
    return re.sub(r"^[A-D][).:]\s*", "", choice.strip())


def read_split(split):
    filename, key = FILES[split]
    payload = json.loads(Path(filename).read_text(encoding="utf-8"))
    return payload[key]


def model_question(row):
    """Whitelist only fields also present in the independent test split.

    In particular, organize.goal and act_plan can reveal the correct action.
    Never include contextualize/organize/reason/act_plan or the answer label.
    """
    context = "\n".join(f"{label}: {row[key]}" for key, label in
                        (("instrument", "Instrument"), ("timeframe", "Timeframe"),
                         ("as_of", "As of")) if row.get(key))
    choices = "\n".join(f"{chr(65 + i)}) {choice_text(text)}"
                        for i, text in enumerate(row["choices"]))
    return f"{context}\n\n{row['question']}\n\n{choices}\n\n{ANSWER_INSTRUCTION}".strip()


def example(row):
    return dict(question_id=row["id"], question=model_question(row),
                reference_answers=[chr(65 + row["correct_choice_index"])])


def audit():
    splits = {name: read_split(name) for name in FILES}
    stems = {name: {normalize(r["question"]) for r in rows} for name, rows in splits.items()}
    overlaps = {f"{a}/{b}": len(stems[a] & stems[b]) for a, b in
                (("train", "validation"), ("train", "test"), ("validation", "test"))}
    return dict(dataset="CORA Stage I", rows={k: len(v) for k, v in splits.items()},
                unique_question_stems={k: len(v) for k, v in stems.items()},
                exact_stem_overlap=overlaps)


def evaluation_examples(split="test"):
    if split not in ("validation", "test"):
        raise ValueError("Evaluation split must be validation or test.")
    rows = read_split(split)
    return [example(row) for row in rows]


def training_batches(settings):
    """Sample questions without replacement from the deduplicated training file."""
    rows = read_split("train")
    steps, size = settings["training_steps"], settings["questions_per_step"]
    rng = random.Random(settings["seed"])
    selected = rng.sample(rows, steps * size)
    rows = [dict(example(row), source="CORA train") for row in selected]
    return [rows[i:i + size] for i in range(0, len(rows), size)]
