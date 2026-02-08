# HALOs Model Evaluation

> End-to-end evaluation pipeline for aligned language models using AlpacaEval and LM Evaluation Harness benchmarks.

## Overview

### What is this?

This pipeline evaluates fine-tuned language models on two complementary axes: instruction-following quality (via AlpacaEval) and general NLP capabilities (via LM Evaluation Harness). It takes a model checkpoint and produces structured metrics — win rates, accuracy scores, and aggregate summaries — so you can compare alignment methods, hyperparameters, or training configurations side by side.

### Why use this?

After training an aligned model (via SFT, DPO, KTO, etc.), you need a standardized way to measure whether the alignment actually improved the model. Running benchmarks manually requires coordinating multiple tools (vLLM for sampling, AlpacaEval for judging, lm-eval for benchmarks) and parsing their different output formats. This pipeline handles the full sequence and aggregates results into a single CSV.

### When to use this?

Use this pipeline after any model training or alignment run when you want to:

- Measure instruction-following quality via AlpacaEval win rates
- Assess general capabilities (reasoning, knowledge, safety) via standard benchmarks
- Compare multiple model checkpoints in a structured way

**Example use cases:**
- Evaluating an SFT + DPO aligned model against baselines
- Comparing different alignment methods (DPO vs KTO vs GRPO) on the same base model
- Running a standard benchmark suite before deploying a model

---

## Quick Start

### Prerequisites

- Python 3.10+
- GPU(s) with CUDA support (for vLLM inference and LM Eval)
- A trained model checkpoint (local path or HuggingFace model ID)
- OpenAI API key (for AlpacaEval's LLM judge)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-contextualai-halos-model-evaluation.git
cd workflow-contextualai-halos-model-evaluation
pip install -r requirements.txt

# Install LM Evaluation Harness separately
pip install lm-eval
```

### Basic Usage

Run the full pipeline with a single command:

```bash
export OPENAI_API_KEY="your-api-key"

python scripts/evaluate.py /path/to/model --output_dir results/my_experiment --gpu_count 4
```

Or run individual steps:

```bash
# Step 1: Generate responses to AlpacaEval prompts
python scripts/sample.py /path/to/model --output_file outputs.json --gpu_count 4

# Step 2: Score with AlpacaEval
python scripts/run_alpaca_eval.py outputs.json --annotators_config config/annotators/gpt-4.1.yaml

# Step 3: Run LM Eval Harness benchmarks
python scripts/run_lm_eval.py /path/to/model --output results.log

# Step 4: Summarize all metrics
python scripts/summarize_metrics.py results/ --output model_metrics
```

---

## Project Structure

```
workflow-contextualai-halos-model-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── chat_template.jinja          # Default ChatML template for prompt formatting
│   └── annotators/
│       ├── gpt-4.1.yaml             # AlpacaEval annotator config (GPT-4.1)
│       ├── gpt-4.1-mini.yaml        # AlpacaEval annotator config (GPT-4.1-mini)
│       └── alpaca_eval_prompt.txt    # Prompt template for the LLM judge
├── src/
│   ├── __init__.py
│   ├── sampling/
│   │   ├── __init__.py
│   │   └── sampler.py               # vLLM-based response generation
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── alpaca_eval.py            # AlpacaEval CLI wrapper
│   │   └── lm_eval_harness.py        # LM Eval Harness CLI wrapper
│   └── metrics/
│       ├── __init__.py
│       └── summarize.py              # Log parsing and metric aggregation
├── scripts/
│   ├── evaluate.py                   # Full pipeline (all 4 steps)
│   ├── sample.py                     # Step 1: Generate responses
│   ├── run_alpaca_eval.py            # Step 2: AlpacaEval scoring
│   ├── run_lm_eval.py               # Step 3: LM Eval benchmarks
│   └── summarize_metrics.py          # Step 4: Aggregate metrics
└── tests/
    ├── __init__.py
    └── test_metrics.py               # Unit tests for metric parsing
```

**Why this structure?** The pipeline has four distinct stages (sampling, AlpacaEval, LM Eval, summarization) that each have different dependencies and can run independently. Separating them into `src/sampling/`, `src/evaluation/`, and `src/metrics/` reflects these responsibilities. The `scripts/` directory provides both individual entry points and a combined `evaluate.py` orchestrator.

---

## Configuration

### AlpacaEval Annotator Configs

The `config/annotators/` directory contains YAML configs for the AlpacaEval LLM judge. These control which OpenAI model is used as the annotator and how its responses are parsed.

| Config File | Judge Model | Description |
|-------------|-------------|-------------|
| `gpt-4.1.yaml` | GPT-4.1 | Higher quality annotations, higher cost |
| `gpt-4.1-mini.yaml` | GPT-4.1-mini | Faster and cheaper, slightly lower quality |

### Chat Template

The `config/chat_template.jinja` file defines the ChatML prompt format used during sampling. Override it with `--chat_template` if your model uses a different template.

### Key Parameters

| Parameter | Script | Description | Default |
|-----------|--------|-------------|---------|
| `--gpu_count` | `sample.py`, `evaluate.py` | GPUs for vLLM tensor parallelism | `1` |
| `--temperature` | `sample.py`, `evaluate.py` | Sampling temperature | `0.7` |
| `--top_p` | `sample.py` | Nucleus sampling threshold | `0.95` |
| `--max_tokens` | `sample.py`, `evaluate.py` | Maximum generation length | `2048` |
| `--stop_token` | `sample.py` | End-of-generation token | `<\|im_end\|>` |
| `--tasks` | `run_lm_eval.py` | Comma-separated benchmark tasks | Standard suite |
| `--batch_size` | `run_lm_eval.py` | Evaluation batch size | `auto` |
| `--annotators_config` | `run_alpaca_eval.py` | Path to annotator YAML | AlpacaEval default |

---

## Detailed Usage

### Step 1: Sample for AlpacaEval

Generate model responses to the 805 AlpacaEval instructions using vLLM:

```bash
python scripts/sample.py /path/to/model \
    --output_file outputs.json \
    --gpu_count 4 \
    --temperature 0.7 \
    --max_tokens 2048
```

The output JSON contains `instruction` and `output` fields compatible with AlpacaEval.

### Step 2: Run AlpacaEval

Score the responses using an LLM judge:

```bash
export OPENAI_API_KEY="your-key"

python scripts/run_alpaca_eval.py outputs.json \
    --annotators_config config/annotators/gpt-4.1.yaml \
    --output_path results/alpaca_eval/
```

This produces length-controlled win rate (LCWR) and raw win rate (WR).

### Step 3: Run LM Eval Harness

Evaluate on standard NLP benchmarks:

```bash
python scripts/run_lm_eval.py /path/to/model \
    --tasks winogrande,mmlu,gsm8k_cot,bbh_cot_fewshot,arc_easy,arc_challenge,hellaswag,ifeval \
    --output results/lm_eval.log
```

**Notes:**
- Use `--no_parallelize` for single-GPU evaluation.
- Use `--confirm_run_unsafe_code` for tasks like HumanEval that execute generated code.
- GSM8K with chain-of-thought may need a fixed `--batch_size` instead of `auto`.

### Step 4: Summarize Metrics

Aggregate results from log files into CSV and JSON:

```bash
python scripts/summarize_metrics.py results/ --output model_metrics
```

This produces `model_metrics.csv` and `model_metrics.json` with one row per model, containing all benchmark scores and an average.

### Running the Full Pipeline

The `evaluate.py` script chains all four steps:

```bash
python scripts/evaluate.py /path/to/model \
    --output_dir results/experiment_1 \
    --gpu_count 4 \
    --annotators_config config/annotators/gpt-4.1.yaml
```

Skip individual steps with `--skip_sampling`, `--skip_alpaca_eval`, or `--skip_lm_eval`.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout. Format with your preferred formatter (e.g., `black`, `ruff`).

---

## References

- [ContextualAI/HALOs](https://github.com/ContextualAI/HALOs) — Source implementation for human-centered loss functions
- [AlpacaEval](https://github.com/tatsu-lab/alpaca_eval) — Instruction-following evaluation framework
- [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) — Standardized NLP benchmark suite

---

## License

This project follows the licensing of the original [HALOs repository](https://github.com/ContextualAI/HALOs).
