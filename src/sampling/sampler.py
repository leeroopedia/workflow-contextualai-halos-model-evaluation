"""
AlpacaEval response sampler using vLLM for fast inference.

Loads a trained model checkpoint and generates responses to AlpacaEval prompts
using vLLM's tensor-parallel inference. Outputs are formatted for compatibility
with the `alpaca_eval evaluate` command.
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

# Default chat template (ChatML format)
DEFAULT_CHAT_TEMPLATE = """\
{% if not add_generation_prompt is defined %}
{% set add_generation_prompt = false %}
{% endif %}
{% for message in messages %}
{{ '\\n<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' }}
{%- endfor %}
{%- if add_generation_prompt %}
{{ '\\n<|im_start|>assistant' }}
{% endif %}"""


class StreamingJSONWriter:
    """Writes JSON arrays to a file in a streaming fashion."""

    def __init__(self, file) -> None:
        self.file = file
        self.is_first = True
        self.file.write("[\n")

    def write_item(self, item: Dict[str, Any]) -> None:
        """Write a single item to the JSON array."""
        if not self.is_first:
            self.file.write(",\n")
        json.dump(item, self.file, indent=2)
        self.is_first = False
        self.file.flush()

    def close(self) -> None:
        """Close the JSON array."""
        self.file.write("\n]")
        self.file.flush()


class AlpacaEvalSampler:
    """
    Generates responses to AlpacaEval prompts using vLLM.

    This class handles loading the model, formatting prompts with the chat
    template, generating responses via vLLM, and writing outputs in the
    format expected by AlpacaEval.

    Args:
        model_path: Path to the model checkpoint or HuggingFace model ID.
        gpu_count: Number of GPUs for tensor parallelism.
        temperature: Sampling temperature.
        top_p: Top-p (nucleus) sampling parameter.
        max_tokens: Maximum number of tokens to generate per response.
        stop_token: Token that signals the end of generation.
        chat_template_path: Optional path to a custom Jinja2 chat template.
    """

    def __init__(
        self,
        model_path: str,
        gpu_count: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        stop_token: str = "<|im_end|>",
        chat_template_path: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.gpu_count = gpu_count
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.stop_token = stop_token
        self.chat_template_path = chat_template_path

    def _load_tokenizer(self) -> AutoTokenizer:
        """Load and configure the tokenizer with the chat template."""
        tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        if self.chat_template_path and Path(self.chat_template_path).exists():
            tokenizer.chat_template = Path(self.chat_template_path).read_text()
        else:
            tokenizer.chat_template = DEFAULT_CHAT_TEMPLATE

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        return tokenizer

    def _format_prompt(self, tokenizer: AutoTokenizer, instruction: str) -> str:
        """Format an instruction into a chat-templated prompt string."""
        messages = [{"role": "user", "content": instruction}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _clean_output(self, text: str) -> str:
        """Remove chat template tokens from generated text."""
        return re.sub(r"<?\|(im_start|im_end)\|>?", "", text.strip())

    def generate(
        self,
        output_file: str,
        dataset_name: str = "tatsu-lab/alpaca_eval",
        split: str = "eval",
        num_samples_per_prompt: int = 1,
        batch_size: int = 1000,
        num_prompts: Optional[int] = None,
    ) -> int:
        """
        Generate responses and write them to a JSON file.

        Args:
            output_file: Path to write the output JSON file.
            dataset_name: HuggingFace dataset identifier for AlpacaEval.
            split: Dataset split to use.
            num_samples_per_prompt: Number of responses per prompt.
            batch_size: Number of prompts to process per vLLM batch.
            num_prompts: Optional limit on the number of prompts to process.

        Returns:
            Number of prompts processed.
        """
        from vllm import LLM, SamplingParams
        import datasets

        logger.info("Loading model from %s with %d GPUs", self.model_path, self.gpu_count)
        llm = LLM(model=self.model_path, tensor_parallel_size=self.gpu_count)
        tokenizer = self._load_tokenizer()

        sampling_params = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=[self.stop_token],
            n=num_samples_per_prompt,
        )

        logger.info("Loading AlpacaEval dataset...")
        dataset = datasets.load_dataset(dataset_name, split=split)
        instructions = [row["instruction"] for row in dataset]
        if num_prompts is not None:
            instructions = instructions[:num_prompts]

        # Format all prompts
        formatted_prompts = [
            self._format_prompt(tokenizer, instr) for instr in instructions
        ]

        prompt_idx = 0
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            writer = StreamingJSONWriter(f)

            # Process in batches
            for batch_start in range(0, len(formatted_prompts), batch_size):
                batch_end = min(batch_start + batch_size, len(formatted_prompts))
                batch_prompts = formatted_prompts[batch_start:batch_end]
                batch_instructions = instructions[batch_start:batch_end]

                logger.info(
                    "Generating responses for prompts %d-%d of %d",
                    batch_start,
                    batch_end,
                    len(formatted_prompts),
                )
                responses = llm.generate(batch_prompts, sampling_params)

                for instruction, response in zip(batch_instructions, responses):
                    for sample_idx, sample in enumerate(response.outputs):
                        output = {
                            "instruction": instruction,
                            "output": self._clean_output(sample.text),
                            "generator": self.model_path,
                            "dataset": "alpacaeval",
                            "prompt_id": prompt_idx,
                            "sample_id": sample_idx,
                        }
                        writer.write_item(output)
                    prompt_idx += 1

            writer.close()

        # Clean up vLLM distributed state
        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )
            destroy_model_parallel()
            destroy_distributed_environment()
        except ImportError:
            pass

        logger.info("Generated responses for %d prompts -> %s", prompt_idx, output_file)
        return prompt_idx
