"""Tests for the metrics summarization module."""

import json
import os
import tempfile

from src.metrics.summarize import MetricsSummarizer


def test_extract_model_name_from_path():
    summarizer = MetricsSummarizer()
    assert summarizer._extract_model_name_from_path("/models/llama3-8B/FINAL") == "llama3-8B"
    assert summarizer._extract_model_name_from_path("/models/my-model") == "my-model"
    assert summarizer._extract_model_name_from_path("single-name") == "single-name"


def test_extract_alpaca_eval_metrics():
    summarizer = MetricsSummarizer()

    log_text = (
        "my-model/FINAL  42.50  55.30  1234.56  805  805\n"
    )
    results = summarizer.extract_alpaca_eval_metrics(log_text)

    assert "my-model" in results
    assert results["my-model"]["alpacaeval_lcwr"] == 42.50
    assert results["my-model"]["alpacaeval_wr"] == 55.30


def test_extract_alpaca_eval_metrics_empty():
    summarizer = MetricsSummarizer()
    results = summarizer.extract_alpaca_eval_metrics("no relevant content here")
    assert results == {}


def test_extract_lm_eval_metrics():
    summarizer = MetricsSummarizer()

    log_text = (
        'pretrained=/models/llama3-8B/FINAL,parallelize=True\n'
        '|   Tasks   |Version|Filter|n-shot| Metric |   |Value |   |Stderr|\n'
        '|-----------|-------|------|------|--------|---|------|---|------|\n'
        '|winogrande |      1|none  |     5|acc     |↑  |78.45 |±  | 1.20 |\n'
        '|arc_easy   |      1|none  |     0|acc     |↑  |82.30 |±  | 0.90 |\n'
    )

    results = summarizer.extract_lm_eval_metrics(log_text)
    assert results is not None
    assert results["model_name"] == "llama3-8B"
    assert results["winogrande-acc"] == 78.45
    assert results["arc_easy-acc"] == 82.30
    assert "avg" in results


def test_extract_lm_eval_metrics_no_model():
    summarizer = MetricsSummarizer()
    results = summarizer.extract_lm_eval_metrics("no model info here")
    assert results is None


def test_process_file():
    summarizer = MetricsSummarizer()

    log_content = (
        'pretrained=/models/test-model/FINAL,parallelize=True\n'
        '|   Tasks   |Version|Filter|n-shot| Metric |   |Value |   |Stderr|\n'
        '|-----------|-------|------|------|--------|---|------|---|------|\n'
        '|hellaswag  |      1|none  |    10|acc     |↑  |65.10 |±  | 0.50 |\n'
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
        f.write(log_content)
        tmp_path = f.name

    try:
        result = summarizer.process_file(tmp_path)
        assert result is not None
        assert result["model_name"] == "test-model"
        assert result["hellaswag-acc"] == 65.10
    finally:
        os.unlink(tmp_path)


def test_process_directory():
    summarizer = MetricsSummarizer()

    with tempfile.TemporaryDirectory() as tmpdir:
        log_content = (
            'pretrained=/models/model-a/FINAL\n'
            '|   Tasks   |Version|Filter|n-shot| Metric |   |Value |   |Stderr|\n'
            '|-----------|-------|------|------|--------|---|------|---|------|\n'
            '|mmlu       |      1|none  |     5|acc     |↑  |70.00 |±  | 1.00 |\n'
        )

        with open(os.path.join(tmpdir, "run1.log"), "w") as f:
            f.write(log_content)

        results = summarizer.process(tmpdir)
        assert len(results) == 1
        assert results[0]["model_name"] == "model-a"


def test_save_outputs():
    summarizer = MetricsSummarizer()

    results = [
        {
            "model_name": "test-model",
            "winogrande-acc": 78.0,
            "avg": 78.0,
        }
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        base = os.path.join(tmpdir, "output")
        summarizer.save(results, output_base=base)

        assert os.path.exists(f"{base}.csv")
        assert os.path.exists(f"{base}.json")

        with open(f"{base}.json") as f:
            data = json.load(f)
        assert len(data) == 1
        assert data[0]["model_name"] == "test-model"
