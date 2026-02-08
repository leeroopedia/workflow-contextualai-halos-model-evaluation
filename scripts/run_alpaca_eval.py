#!/usr/bin/env python3
"""
Run AlpacaEval evaluation on model outputs.

Requires the OPENAI_API_KEY environment variable to be set, since
AlpacaEval uses GPT-4 (or GPT-4.1) as a judge.

Usage:
    python scripts/run_alpaca_eval.py outputs.json
    python scripts/run_alpaca_eval.py outputs.json --annotators_config config/annotators/gpt-4.1.yaml
    python scripts/run_alpaca_eval.py --help
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import run_alpaca_eval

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
        "model_outputs",
        type=str,
        help="Path to model outputs JSON (must have 'instruction' and 'output' fields)",
    )
    parser.add_argument(
        "--annotators_config",
        type=str,
        default=None,
        help="Path to annotator YAML config (default: AlpacaEval default)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Directory to save evaluation results",
    )
    parser.add_argument(
        "--max_instances",
        type=int,
        default=None,
        help="Maximum number of instances to evaluate",
    )

    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        logger.warning(
            "OPENAI_API_KEY is not set. AlpacaEval requires an OpenAI API key "
            "for the LLM judge."
        )

    logger.info("Starting AlpacaEval evaluation...")
    logger.info("Model outputs: %s", args.model_outputs)

    results_dir = run_alpaca_eval(
        model_outputs=args.model_outputs,
        annotators_config=args.annotators_config,
        output_path=args.output_path,
        max_instances=args.max_instances,
    )

    logger.info("AlpacaEval results saved to: %s", results_dir)


if __name__ == "__main__":
    main()
