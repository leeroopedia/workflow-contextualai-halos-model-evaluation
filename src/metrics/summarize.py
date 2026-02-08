"""
Metrics summarization for model evaluation results.

Parses log files from AlpacaEval and LM Evaluation Harness runs,
extracts key metrics, and aggregates them into structured CSV/JSON
output for easy comparison across multiple experiments.
"""

import csv
import glob
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class MetricsSummarizer:
    """
    Aggregates evaluation metrics from log files into structured output.

    Parses both AlpacaEval results (LCWR, WR) and LM Eval Harness
    results (per-task accuracy) from log files, and produces CSV and
    JSON summaries.

    Example:
        summarizer = MetricsSummarizer()
        results = summarizer.process("logs/")
        summarizer.save(results, output_base="model_metrics")
    """

    # Pattern to match AlpacaEval result tables
    ALPACA_PATTERN = re.compile(
        r"([^\s]+(?:\/[^\s]+)*)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+"
        r"(?:\d+\.\d+)\s+(?:\d+)\s+(?:\d+)"
    )

    # Pattern to match LM Eval Harness result table rows
    LM_EVAL_ROW_PATTERN = re.compile(
        r"\|([^|]+?)\s*\|\s*(\d+)?\s*\|\s*([^|]+?)\s*\|\s*(\d*)\s*\|"
        r"\s*([^|]+?)\s*\|\s*([↑↓]?)\s*\|\s*(\d+\.\d+)\s*\|\s*±\s*\|"
        r"\s*([^|]*)\s*\|"
    )

    # Pattern to extract model name from lm_eval args
    MODEL_NAME_PATTERN = re.compile(r"pretrained=([^,]+)")

    def extract_alpaca_eval_metrics(self, text: str) -> Dict[str, Dict[str, float]]:
        """
        Extract AlpacaEval metrics from log text.

        Args:
            text: Raw log file content.

        Returns:
            Dictionary mapping model names to their AlpacaEval metrics
            (alpacaeval_lcwr and alpacaeval_wr).
        """
        matches = self.ALPACA_PATTERN.findall(text)
        if not matches:
            return {}

        results = {}
        for match in matches:
            model_path = match[0].strip()
            lcwr = float(match[1].strip())
            wr = float(match[2].strip())

            model_name = self._extract_model_name_from_path(model_path)
            results[model_name] = {
                "alpacaeval_lcwr": lcwr,
                "alpacaeval_wr": wr,
            }

        return results

    def extract_lm_eval_metrics(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Extract LM Evaluation Harness metrics from log text.

        Args:
            text: Raw log file content.

        Returns:
            Dictionary with model_name and per-task metric values,
            or None if no metrics are found.
        """
        results: Dict[str, Any] = {}

        model_match = self.MODEL_NAME_PATTERN.search(text)
        if not model_match:
            return None

        model_path = model_match.group(1)
        results["model_name"] = self._extract_model_name_from_path(model_path)

        matches = self.LM_EVAL_ROW_PATTERN.findall(text)

        for match in matches:
            task = match[0].strip()
            metric = match[4].strip()
            value = match[6].strip()
            stderr = match[7].strip()

            # Skip header, separator, or empty rows
            if not task or task in ("Tasks", "Groups") or "--" in task:
                continue
            # Skip subtask breakdowns
            if task.startswith("- ") or task.startswith(" "):
                continue

            key = f"{task}-{metric}"
            results[key] = float(value)

            if stderr and stderr != "N/A":
                try:
                    results[f"{key}_stderr"] = float(stderr)
                except ValueError:
                    pass

        # Merge in any AlpacaEval metrics for this model
        alpaca_metrics = self.extract_alpaca_eval_metrics(text)
        if results["model_name"] in alpaca_metrics:
            results.update(alpaca_metrics[results["model_name"]])

        # Compute average across benchmark metrics
        metric_values = [
            v
            for k, v in results.items()
            if k != "model_name"
            and not k.endswith("_stderr")
            and not k.startswith("alpacaeval_")
            and isinstance(v, (int, float))
        ]
        if metric_values:
            results["avg"] = round(sum(metric_values) / len(metric_values), 4)

        return results

    def process_file(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Process a single log file and extract metrics.

        Args:
            file_path: Path to the log file.

        Returns:
            Dictionary of extracted metrics, or None if no metrics found.
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            results = self.extract_lm_eval_metrics(content)
            if results:
                logger.info("Found metrics for model: %s in %s", results["model_name"], file_path)
                return results

            logger.info("No metrics found in: %s", file_path)
            return None
        except Exception as e:
            logger.error("Error processing %s: %s", file_path, e)
            return None

    def process(self, path: str) -> List[Dict[str, Any]]:
        """
        Process a log file or directory of log files.

        Args:
            path: Path to a single .log file or a directory containing .log files.

        Returns:
            List of metric dictionaries, one per model found.
        """
        path_obj = Path(path)

        if path_obj.is_file():
            result = self.process_file(str(path_obj))
            return [result] if result else []

        if path_obj.is_dir():
            log_files = sorted(glob.glob(os.path.join(str(path_obj), "*.log")))
            if not log_files:
                logger.warning("No .log files found in %s", path)
                return []

            logger.info("Found %d log files in %s", len(log_files), path)
            results = []
            for log_file in log_files:
                result = self.process_file(log_file)
                if result:
                    results.append(result)
            return results

        logger.error("Path not found: %s", path)
        return []

    def save(
        self,
        results: List[Dict[str, Any]],
        output_base: str = "model_metrics",
    ) -> None:
        """
        Save aggregated metrics to CSV and JSON files.

        Args:
            results: List of metric dictionaries from process().
            output_base: Base filename (without extension) for output files.
        """
        if not results:
            logger.warning("No results to save.")
            return

        # Collect all unique metric keys
        all_metrics = set()
        for result in results:
            all_metrics.update(
                k for k in result.keys()
                if k not in ("model_name", "avg") and not k.endswith("_stderr")
            )

        alpaca_metrics = sorted(m for m in all_metrics if m.startswith("alpacaeval_"))
        other_metrics = sorted(m for m in all_metrics if not m.startswith("alpacaeval_"))
        fieldnames = ["model_name"] + alpaca_metrics + other_metrics + ["avg"]

        # Write CSV
        csv_file = f"{output_base}.csv"
        with open(csv_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for result in results:
                row = {field: result.get(field) for field in fieldnames}
                writer.writerow(row)
        logger.info("CSV saved to %s", csv_file)

        # Write JSON
        json_file = f"{output_base}.json"
        with open(json_file, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("JSON saved to %s", json_file)

    def print_summary(self, results: List[Dict[str, Any]]) -> None:
        """Print a human-readable summary table to stdout."""
        if not results:
            print("No results to display.")
            return

        has_alpaca = any("alpacaeval_lcwr" in r for r in results)

        print(f"\n{'Model Name':<30} | {'Avg Score':<10}", end="")
        if has_alpaca:
            print(f" | {'LCWR':<10} | {'WR':<10}", end="")
        print()
        print("-" * 75)

        for result in sorted(results, key=lambda x: x.get("avg", 0), reverse=True):
            name = result.get("model_name", "Unknown")
            avg = result.get("avg", "N/A")
            line = f"{name:<30} | {avg if avg == 'N/A' else f'{avg:<10.4f}'}"

            if has_alpaca:
                lcwr = result.get("alpacaeval_lcwr", "N/A")
                wr = result.get("alpacaeval_wr", "N/A")
                line += f" | {lcwr if lcwr == 'N/A' else f'{lcwr:<10.2f}'}"
                line += f" | {wr if wr == 'N/A' else f'{wr:<10.2f}'}"

            print(line)

        print("-" * 75)

    @staticmethod
    def _extract_model_name_from_path(model_path: str) -> str:
        """Extract a clean model name from a filesystem path."""
        if "/" in model_path:
            parts = model_path.split("/")
            for i in range(len(parts) - 1, -1, -1):
                if parts[i] and parts[i] != "FINAL":
                    return parts[i]
        return model_path
