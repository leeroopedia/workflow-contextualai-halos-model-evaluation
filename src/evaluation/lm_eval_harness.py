"""
LM Evaluation Harness runner.

Wraps the `lm_eval` CLI to run standardized NLP benchmarks on a model
checkpoint. Supports tasks like ARC, WinoGrande, MMLU, GSM8K, BBH,
HellaSwag, and IFEval.
"""

import logging
import subprocess
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# Default benchmark tasks used in HALOs evaluation
DEFAULT_TASKS = [
    "winogrande",
    "mmlu",
    "gsm8k_cot",
    "bbh_cot_fewshot",
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "ifeval",
]


def run_lm_eval(
    model_path: str,
    tasks: Optional[List[str]] = None,
    batch_size: str = "auto",
    output_path: Optional[str] = None,
    num_fewshot: Optional[int] = None,
    parallelize: bool = True,
    confirm_run_unsafe_code: bool = False,
    extra_args: Optional[List[str]] = None,
) -> str:
    """
    Run LM Evaluation Harness benchmarks on a model.

    This calls the `lm_eval` CLI to evaluate a HuggingFace model on
    standardized NLP benchmarks. Results are printed to stdout and
    optionally saved to a file.

    Args:
        model_path: Path to model checkpoint or HuggingFace model ID.
        tasks: List of benchmark task names. Defaults to the standard
            HALOs evaluation suite.
        batch_size: Batch size for evaluation. Use 'auto' for automatic
            selection, or specify an integer as a string.
        output_path: Optional path to save log output.
        num_fewshot: Override the default number of few-shot examples.
        parallelize: Whether to enable model parallelism across GPUs.
        confirm_run_unsafe_code: Set True for tasks that execute code
            (e.g., HumanEval, MBPP).
        extra_args: Additional CLI arguments to pass to lm_eval.

    Returns:
        The stdout output from lm_eval.

    Raises:
        RuntimeError: If lm_eval fails.
    """
    if tasks is None:
        tasks = DEFAULT_TASKS

    model_args = f"pretrained={model_path}"
    if parallelize:
        model_args += ",parallelize=True"

    cmd = [
        "lm_eval",
        "--model", "hf",
        "--model_args", model_args,
        "--tasks", ",".join(tasks),
        "--batch_size", str(batch_size),
    ]

    if num_fewshot is not None:
        cmd.extend(["--num_fewshot", str(num_fewshot)])

    if confirm_run_unsafe_code:
        cmd.append("--confirm_run_unsafe_code")

    if extra_args:
        cmd.extend(extra_args)

    logger.info("Running LM Eval Harness: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        logger.error("lm_eval stderr:\n%s", result.stderr)
        raise RuntimeError(
            f"lm_eval failed with exit code {result.returncode}:\n{result.stderr}"
        )

    output = result.stdout
    logger.info("LM Eval Harness output:\n%s", output)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(output)
        logger.info("Results saved to %s", output_path)

    return output
