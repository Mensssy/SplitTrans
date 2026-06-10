import json
import math

from examples.f1.eval_narrativeqa_f1 import clean_prediction, evaluate_file, f1_score, normalize_answer


def test_clean_prediction_removes_common_prefixes_and_keeps_first_line():
    assert clean_prediction("Answer: Alice Smith\nExplanation: ...") == "Alice Smith"
    assert clean_prediction("Final answer - `Phoenix, Arizona`") == "Phoenix, Arizona"


def test_normalize_answer_uses_squad_style_rules():
    assert normalize_answer("The Phoenix, Arizona!") == "phoenix arizona"


def test_f1_score_counts_token_overlap():
    assert math.isclose(f1_score("high school student", "a high school student in phoenix"), 0.75)


def test_evaluate_file_uses_best_reference(tmp_path):
    path = tmp_path / "predictions.jsonl"
    records = [
        {
            "question": "Who?",
            "answer": ["wrong answer", "Alice Smith"],
            "prediction": "Answer: Alice Smith",
        },
        {
            "question": "Where?",
            "answer": ["Phoenix, Arizona"],
            "prediction": "Phoenix",
        },
    ]
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

    result = evaluate_file(path)

    assert result["total"] == 2
    assert result["missing_answer"] == 0
    assert result["exact_match"] == 50.0
    assert result["f1"] == 83.33333333333333
