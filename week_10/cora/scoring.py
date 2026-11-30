"""The same deterministic option scorer supplies RL rewards and evaluation."""
import re
import statistics

SCORER_VERSION = "cora-explicit-letter-v1"


def extract_answer(text):
    # Ignore a reasoning block, if a caller uses a model that emits one.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).replace("**", "").strip()
    # Use the last explicitly marked final answer, never an A-D in a discussion.
    for pattern in (r"(?im)^\s*(?:\d+[.)]\s*)?final answer\s*:\s*(.*?)\s*$",
                    r"(?im)^\s*(?:\d+[.)]\s*)?(?:answer\s*:|the correct answer is)\s*(.*?)\s*$"):
        matches = re.findall(pattern, text)
        if matches:
            candidate = matches[-1].strip()
            return candidate[0].upper() if re.fullmatch(r"[A-D][.)]?", candidate, re.I) else None
    return text[0].upper() if re.fullmatch(r"[A-D][.)]?", text, re.I) else None


def score(response, reference):
    predicted = extract_answer(response)
    return dict(predicted_answer=predicted, correct=predicted == reference,
                valid_format=predicted is not None)


def grade_output(output, examples, seeds):
    if [trial["seed"] for trial in output["outputs"]] != seeds:
        raise ValueError("Returned trials do not match requested seeds.")
    for number, trial in enumerate(output["outputs"], 1):
        if [r["question"] for r in trial["responses"]] != [q["question"] for q in examples]:
            raise ValueError("Returned questions do not match evaluation inputs.")
        trial["trial"] = number
        for row, item in zip(trial["responses"], examples):
            row.update(item)
            row["judge"] = score(row["response"], item["reference_answers"][0])
    return output


def summary(output):
    trials = []
    for trial in output["outputs"]:
        answers = trial["responses"]
        if not answers:
            raise ValueError("Cannot score an empty evaluation.")
        correct = sum(a["judge"]["correct"] for a in answers)
        trials.append(dict(seed=trial["seed"], correct=correct, total=len(answers),
                           accuracy_percent=100 * correct / len(answers),
                           invalid_answers=sum(not a["judge"]["valid_format"] for a in answers)))
    accuracies = [t["accuracy_percent"] for t in trials]
    return dict(trials=trials, mean_accuracy_percent=statistics.mean(accuracies),
                sample_std_percentage_points=statistics.stdev(accuracies) if len(accuracies) > 1 else None)
