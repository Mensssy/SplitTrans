from split_infer.datasets.narrativeqa import NarrativeQAPromptDataset


def test_narrativeqa_prompt_dataset_iterates_rows_in_order():
    dataset = NarrativeQAPromptDataset.__new__(NarrativeQAPromptDataset)
    dataset.max_context_length = 8
    dataset.dataset = [
        {
            "question": {"text": "question 1"},
            "answers": [{"text": "answer 1a"}, {"text": "answer 1b"}],
            "document": {"summary": {"text": "context 1 longer than limit"}},
        },
        {
            "question": {"text": "question 2"},
            "answer": [{"text": "answer 2"}],
            "document": {"text": "context 2"},
        },
    ]

    rows = list(dataset)

    assert rows == [
        {
            "text": "question 1",
            "answer": ["answer 1a", "answer 1b"],
            "context": "context ",
        },
        {
            "text": "question 2",
            "answer": ["answer 2"],
            "context": "context ",
        },
    ]


def test_narrativeqa_prompt_dataset_rejects_invalid_context_length():
    try:
        NarrativeQAPromptDataset(max_context_length=0)
    except ValueError as exc:
        assert "max_context_length" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_narrativeqa_prompt_dataset_rejects_empty_parquet_directory(tmp_path):
    try:
        NarrativeQAPromptDataset(data_file=str(tmp_path))
    except ValueError as exc:
        assert "No parquet files" in str(exc)
    else:
        raise AssertionError("expected ValueError")
