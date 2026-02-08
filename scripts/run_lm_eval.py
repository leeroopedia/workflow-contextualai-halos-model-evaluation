#!/usr/bin/env python3
"""
Run LM Evaluation Harness benchmarks on a model.

Default tasks: winogrande, mmlu, gsm8k_cot, bbh_cot_fewshot,
arc_easy, arc_challenge, hellaswag, ifeval.

Usage:
    python scripts/run_lm_eval.py /path/to/model
    python scripts/run_lm_eval.py /path/to/model --tasks mmlu,arc_easy --output results.log
    python scripts/run_lm_eval.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import run_lm_eval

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
        "model_path",
        type=str,
        help="Path to model checkpoint or HuggingFace model ID",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Comma-separated task names (default: standard HALOs suite)",
    )
    parser.add_argument(
        "--batch_size",
        type=str,
        default="auto",
        help="Batch size: 'auto' or an integer (default: auto)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save the evaluation log output",
    )
    parser.add_argument(
        "--num_fewshot",
        type=int,
        default=None,
        help="Override default number of few-shot examples",
    )
    parser.add_argument(
        "--no_parallelize",
        action="store_true",
        help="Disable model parallelism across GPUs",
    )
    parser.add_argument(
        "--confirm_run_unsafe_code",
        action="store_true",
        help="Allow tasks that execute code (e.g., HumanEval)",
    )

    args = parser.parse_args()

    tasks = args.tasks.split(",") if args.tasks else None

    logger.info("Starting LM Evaluation Harness...")
    logger.info("Model: %s", args.model_path)
    logger.info("Tasks: %s", tasks or "default suite")

    output = run_lm_eval(
        model_path=args.model_path,
        tasks=tasks,
        batch_size=args.batch_size,
        output_path=args.output,
        num_fewshot=args.num_fewshot,
        parallelize=not args.no_parallelize,
        confirm_run_unsafe_code=args.confirm_run_unsafe_code,
    )

    print(output)
    logger.info("LM Eval Harness completed.")


if __name__ == "__main__":
    main()
