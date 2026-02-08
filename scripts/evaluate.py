#!/usr/bin/env python3
"""
Run the full evaluation pipeline: sample, AlpacaEval, LM Eval Harness, and summarize.

This is a convenience script that orchestrates all four evaluation steps
in sequence. Each step can also be run independently using the individual
scripts in this directory.

Usage:
    python scripts/evaluate.py /path/to/model --output_dir results/my_experiment
    python scripts/evaluate.py /path/to/model --skip_alpaca_eval --skip_lm_eval
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.sampling import AlpacaEvalSampler
from src.evaluation.alpaca_eval import run_alpaca_eval
from src.evaluation.lm_eval_harness import run_lm_eval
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
        "model_path",
        type=str,
        help="Path to model checkpoint or HuggingFace model ID",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Directory for all evaluation outputs (default: results)",
    )
    parser.add_argument(
        "--gpu_count",
        type=int,
        default=1,
        help="Number of GPUs for vLLM sampling (default: 1)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=2048,
        help="Max tokens for generation (default: 2048)",
    )
    parser.add_argument(
        "--annotators_config",
        type=str,
        default=None,
        help="Path to AlpacaEval annotator YAML config",
    )
    parser.add_argument(
        "--lm_eval_tasks",
        type=str,
        default=None,
        help="Comma-separated LM Eval tasks (default: standard suite)",
    )
    parser.add_argument(
        "--skip_sampling",
        action="store_true",
        help="Skip the sampling step (use existing outputs.json)",
    )
    parser.add_argument(
        "--skip_alpaca_eval",
        action="store_true",
        help="Skip AlpacaEval scoring",
    )
    parser.add_argument(
        "--skip_lm_eval",
        action="store_true",
        help="Skip LM Eval Harness benchmarks",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_file = output_dir / "alpaca_eval_outputs.json"
    lm_eval_log = output_dir / "lm_eval_results.log"

    # Step 1: Sample for AlpacaEval
    if not args.skip_sampling:
        logger.info("=" * 60)
        logger.info("Step 1: Sampling responses for AlpacaEval")
        logger.info("=" * 60)

        sampler = AlpacaEvalSampler(
            model_path=args.model_path,
            gpu_count=args.gpu_count,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        num_processed = sampler.generate(output_file=str(samples_file))
        logger.info("Sampled %d prompts.", num_processed)
    else:
        logger.info("Skipping sampling step.")

    # Step 2: Run AlpacaEval
    if not args.skip_alpaca_eval:
        logger.info("=" * 60)
        logger.info("Step 2: Running AlpacaEval scoring")
        logger.info("=" * 60)

        alpaca_results_dir = str(output_dir / "alpaca_eval_results")
        run_alpaca_eval(
            model_outputs=str(samples_file),
            annotators_config=args.annotators_config,
            output_path=alpaca_results_dir,
        )
        logger.info("AlpacaEval results in %s", alpaca_results_dir)
    else:
        logger.info("Skipping AlpacaEval.")

    # Step 3: Run LM Eval Harness
    if not args.skip_lm_eval:
        logger.info("=" * 60)
        logger.info("Step 3: Running LM Eval Harness benchmarks")
        logger.info("=" * 60)

        tasks = args.lm_eval_tasks.split(",") if args.lm_eval_tasks else None
        run_lm_eval(
            model_path=args.model_path,
            tasks=tasks,
            output_path=str(lm_eval_log),
        )
        logger.info("LM Eval results saved to %s", lm_eval_log)
    else:
        logger.info("Skipping LM Eval Harness.")

    # Step 4: Summarize metrics
    logger.info("=" * 60)
    logger.info("Step 4: Summarizing metrics")
    logger.info("=" * 60)

    summarizer = MetricsSummarizer()
    results = summarizer.process(str(output_dir))

    if results:
        metrics_base = str(output_dir / "model_metrics")
        summarizer.save(results, output_base=metrics_base)
        summarizer.print_summary(results)
    else:
        logger.warning("No metrics to summarize. Individual step logs may not be available yet.")

    logger.info("Evaluation pipeline completed. Results in %s", output_dir)


if __name__ == "__main__":
    main()
