#!/usr/bin/env python3
"""
Generate AlpacaEval responses from a trained model using vLLM.

Usage:
    python scripts/sample.py /path/to/model --output_file outputs.json
    python scripts/sample.py /path/to/model --gpu_count 4 --temperature 0.7
    python scripts/sample.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.sampling import AlpacaEvalSampler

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
        help="Path to the model checkpoint or HuggingFace model ID",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="outputs.json",
        help="Path to save the output JSON file (default: outputs.json)",
    )
    parser.add_argument(
        "--gpu_count",
        type=int,
        default=1,
        help="Number of GPUs for tensor parallelism (default: 1)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Top-p sampling parameter (default: 0.95)",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=2048,
        help="Maximum number of tokens to generate (default: 2048)",
    )
    parser.add_argument(
        "--stop_token",
        type=str,
        default="<|im_end|>",
        help="Stop token for generation (default: <|im_end|>)",
    )
    parser.add_argument(
        "--num_samples_per_prompt",
        type=int,
        default=1,
        help="Number of samples to generate per prompt (default: 1)",
    )
    parser.add_argument(
        "--num_prompts",
        type=int,
        default=None,
        help="Limit the number of prompts to process (default: all)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1000,
        help="Batch size for vLLM generation (default: 1000)",
    )
    parser.add_argument(
        "--chat_template",
        type=str,
        default=None,
        help="Path to a custom Jinja2 chat template file",
    )

    args = parser.parse_args()

    logger.info("Starting AlpacaEval sampling...")
    logger.info("Model: %s", args.model_path)
    logger.info("Output: %s", args.output_file)

    sampler = AlpacaEvalSampler(
        model_path=args.model_path,
        gpu_count=args.gpu_count,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop_token=args.stop_token,
        chat_template_path=args.chat_template,
    )

    num_processed = sampler.generate(
        output_file=args.output_file,
        num_samples_per_prompt=args.num_samples_per_prompt,
        batch_size=args.batch_size,
        num_prompts=args.num_prompts,
    )

    if num_processed == 0:
        logger.error("No prompts were processed.")
        sys.exit(1)

    logger.info("Sampling completed: %d prompts processed.", num_processed)


if __name__ == "__main__":
    main()
