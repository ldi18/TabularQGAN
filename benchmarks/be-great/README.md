# TabularQGAN — GReaT Benchmark

Benchmarking suite for [GReaT](https://github.com/kathrinse/be_great) (Generative Regression with Transformers) on tabular data synthesis. Part of the TabularQGAN research project.

## Requirements

- Python 3.11
- pip

A GPU with CUDA is recommended for training but not required; the scripts fall back to CPU automatically.

## Installation

Clone the repository and create a virtual environment:

```bash
git clone <repo-url>
cd TabularQGAN
pyenv install 3.11.14 && pyenv local 3.11.14
~/.pyenv/versions/3.11.14/bin/python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r benchmarks/be-great/requirements.txt
```

## Data setup

The benchmark scripts expect CSV files under:

```
apps/ehr/training_data/
├── mimic_10_classical_data.csv
└── mimic_15_classical_data.csv
```

Place your datasets there before running. The MIMIC files are not included in this repository due to data access restrictions — obtain them via [PhysioNet](https://physionet.org/content/mimiciii/).

## Running the benchmark

```bash
python be-great/run_benchmarks.py
```

Trained models and quality scores are saved under:

```
benchmarks/be-great/results/
├── models/<dataset>/<run>/
│   ├── hyperparameters.json
│   ├── synthetic_samples.csv
│   ├── quality_scores.csv
│   └── training_loss.csv
└── trainer_runs/<dataset>/
```

Runs are resumable: if a model with the same hyperparameters already exists, training is skipped and quality metrics are recomputed from the saved samples.

### Configuration

The hyperparameter grid is defined at the bottom of [be-great/run_benchmarks.py](be-great/run_benchmarks.py). Key settings:

| Parameter | Default | Description |
|---|---|---|
| `model_type` | `distilgpt2` | HuggingFace model name |
| `epochs` | 1 | Training epochs |
| `learning_rate` | varies | AdamW learning rate |
| `batch_size` | 8 | Training batch size |
| `temperature` | varies | Sampling temperature |
| `sample_k` | 50 | Top-k sampling |
| `sample_max_length` | 50 / 100 | Max generated token length |
| `seed` | varies | RNG seed for reproducibility |

To override the training seed via environment variable:

```bash
BE_GREAT_SEED=42 python be-great/run_benchmarks.py
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
