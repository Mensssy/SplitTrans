import argparse
import json
import re
import string
import sys
from collections import Counter
from pathlib import Path


ANSWER_PREFIX_RE = re.compile(
    r"^\s*(?:final\s+answer|answer|assistant|response|prediction)\s*[:：\-]\s*",
    re.IGNORECASE,
)
ARTICLE_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")


def clean_prediction(text: str) -> str:
    text = str(text).strip()
    text = text.splitlines()[0].strip() if text else ""
    text = ANSWER_PREFIX_RE.sub("", text).strip()
    text = text.strip("\"'`“”‘’ ")
    return text


def normalize_answer(text: str) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = ARTICLE_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def f1_score(prediction: str, ground_truth: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    if not prediction_tokens and not ground_truth_tokens:
        return 1.0
    if not prediction_tokens or not ground_truth_tokens:
        return 0.0

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: list[str]) -> float:
    if not ground_truths:
        return 0.0
    return max(metric_fn(prediction, ground_truth) for ground_truth in ground_truths)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_idx, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_idx, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_idx}: {exc}") from exc


def evaluate_file(path: Path) -> dict[str, float | int]:
    total_f1 = 0.0
    total_em = 0.0
    total = 0
    missing_answer = 0

    for _line_idx, record in iter_jsonl(path):
        prediction = clean_prediction(record.get("prediction", ""))
        answers = record.get("answer", [])
        if isinstance(answers, str):
            answers = [answers]
        answers = [str(answer) for answer in answers if str(answer).strip()]
        if not answers:
            missing_answer += 1

        total_f1 += metric_max_over_ground_truths(f1_score, prediction, answers)
        total_em += metric_max_over_ground_truths(exact_match_score, prediction, answers)
        total += 1

    if total == 0:
        raise ValueError(f"No records found in {path}")

    return {
        "total": total,
        "missing_answer": missing_answer,
        "f1": total_f1 / total * 100.0,
        "exact_match": total_em / total * 100.0,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate NarrativeQA JSONL predictions with average F1 and EM.")
    parser.add_argument("predictions_file", help="JSONL file produced by run_narrativeqa_predictions.py")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = evaluate_file(Path(args.predictions_file).expanduser())
    print(f"total={result['total']}")
    print(f"missing_answer={result['missing_answer']}")
    print(f"f1={result['f1']:.4f}")
    print(f"exact_match={result['exact_match']:.4f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
