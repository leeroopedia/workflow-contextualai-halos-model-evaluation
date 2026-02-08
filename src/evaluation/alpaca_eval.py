"""
AlpacaEval evaluation runner.

Wraps the `alpaca_eval evaluate` CLI command to score model outputs
against a reference model using an LLM judge (e.g., GPT-4.1).
Produces win rates and length-controlled win rates.
"""

import logging
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def run_alpaca_eval(
    model_outputs: str,
    annotators_config: Optional[str] = None,
    output_path: Optional[str] = None,
    max_instances: Optional[int] = None,
) -> str:
    """
    Run AlpacaEval evaluation on model outputs.

    This calls the `alpaca_eval evaluate` CLI, which uses an LLM judge
    (configured via the annotator YAML) to compare the model's responses
    against a reference model and compute win rates.

    Requires the OPENAI_API_KEY environment variable to be set.

    Args:
        model_outputs: Path to the JSON file with model outputs
            (must have 'instruction' and 'output' fields).
        annotators_config: Path to annotator YAML config. If None,
            uses the AlpacaEval default annotator.
        output_path: Directory to save evaluation results. If None,
            uses the default AlpacaEval output location.
        max_instances: Optional limit on the number of instances to evaluate.

    Returns:
        Path to the results directory.

    Raises:
        FileNotFoundError: If the model_outputs file does not exist.
        RuntimeError: If the alpaca_eval command fails.
    """
    model_outputs_path = Path(model_outputs)
    if not model_outputs_path.exists():
        raise FileNotFoundError(f"Model outputs not found: {model_outputs}")

    cmd = ["alpaca_eval", "evaluate", "--model_outputs", str(model_outputs_path)]

    if annotators_config is not None:
        config_path = Path(annotators_config)
        if not config_path.exists():
            raise FileNotFoundError(f"Annotator config not found: {annotators_config}")
        cmd.extend(["--annotators_config", str(config_path)])

    if output_path is not None:
        Path(output_path).mkdir(parents=True, exist_ok=True)
        cmd.extend(["--output_path", str(output_path)])

    if max_instances is not None:
        cmd.extend(["--max_instances", str(max_instances)])

    logger.info("Running AlpacaEval: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        logger.error("AlpacaEval stderr:\n%s", result.stderr)
        raise RuntimeError(
            f"alpaca_eval failed with exit code {result.returncode}:\n{result.stderr}"
        )

    logger.info("AlpacaEval stdout:\n%s", result.stdout)

    results_dir = output_path if output_path else "alpaca_eval_results"
    return results_dir
