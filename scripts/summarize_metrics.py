#!/usr/bin/env python3
"""
Summarize evaluation metrics from log files.

Parses AlpacaEval and LM Eval Harness results from .log files
and aggregates them into CSV and JSON output.

Usage:
    python scripts/summarize_metrics.py logs/
    python scripts/summarize_metrics.py results.log --output my_metrics
    python scripts/summarize_metrics.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import MetricsSummarizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "path",
        type=str,
        help="Path to a log file or directory containing .log files",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="model_metrics",
        help="Base name for output files, without extension (default: model_metrics)",
    )

    args = parser.parse_args()

    summarizer = MetricsSummarizer()

    logger.info("Processing: %s", args.path)
    results = summarizer.process(args.path)

    if not results:
        logger.error("No results found.")
        sys.exit(1)

    summarizer.save(results, output_base=args.output)
    summarizer.print_summary(results)

    logger.info(
        "Extracted metrics for %d model(s). Saved to %s.csv and %s.json",
        len(results),
        args.output,
        args.output,
    )


if __name__ == "__main__":
    main()
