import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys
import random

import numpy as np
import pandas as pd
import logging
import torch
torch.use_deterministic_algorithms(True)
import json
import typing as tp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from types import MethodType
from sklearn import datasets

from sdv.evaluation.single_table import run_diagnostic, evaluate_quality
from sdv.evaluation.single_table import get_column_plot
from sdv.metadata import SingleTableMetadata
from sdmetrics.single_table import NewRowSynthesis

try:
    from transformers import set_seed as _hf_set_seed
except ImportError:  # pragma: no cover - transformers is expected but guard defensively
    _hf_set_seed = None


class ModelMatch(tp.NamedTuple):
    path: str
    config: dict

from be_great import GReaT


def _configure_great_generation(great_model: GReaT) -> None:
    """Align config tokens and ensure generation uses an attention mask."""
    pad_token_id = (
        great_model.tokenizer.pad_token_id
        or getattr(great_model.model.config, "pad_token_id", None)
        or great_model.tokenizer.eos_token_id
    )
    eos_token_id = great_model.tokenizer.eos_token_id or getattr(great_model.model.config, "eos_token_id", None)

    if pad_token_id is not None:
        great_model.model.config.pad_token_id = pad_token_id
        if getattr(great_model.model, "generation_config", None) is not None:
            great_model.model.generation_config.pad_token_id = pad_token_id

    if eos_token_id is not None:
        great_model.model.config.eos_token_id = eos_token_id
        if getattr(great_model.model, "generation_config", None) is not None:
            great_model.model.generation_config.eos_token_id = eos_token_id

    if pad_token_id is None or getattr(great_model.model, "_attention_mask_patched", False):
        return

    original_generate = great_model.model.generate
    mask_pad_id = pad_token_id

    def generate_with_mask(self, *args, **kwargs):
        if "attention_mask" not in kwargs:
            input_ids = kwargs.get("input_ids")
            if input_ids is None and args:
                input_ids = args[0]
            if input_ids is not None:
                kwargs["attention_mask"] = (input_ids != mask_pad_id).long()
        return original_generate(*args, **kwargs)

    great_model.model.generate = MethodType(generate_with_mask, great_model.model)
    great_model.model._attention_mask_patched = True


def _find_matching_models(model_dir: str, config: dict) -> dict:
    """Find existing models matching the config.

    Returns a dict with keys ``exact`` and ``lower`` referencing ``ModelMatch`` entries.
    ``exact`` matches have identical hyperparameters (including epochs).
    ``lower`` matches share all hyperparameters except ``epochs`` and have fewer epochs.
    """
    matches: dict[str, tp.Optional[ModelMatch]] = {"exact": None, "lower": None}
    if not os.path.isdir(model_dir):
        return matches

    try:
        candidate_dirs = sorted(
            (entry for entry in os.scandir(model_dir) if entry.is_dir()),
            key=lambda entry: entry.name,
            reverse=True,
        )
    except FileNotFoundError:
        return matches

    target_epochs = int(config.get("epochs", 0))
    best_lower_epochs = -1
    compare_keys = {key for key in config.keys() if key not in {"epochs", "store_model"}}

    for entry in candidate_dirs:
        hyper_file = os.path.join(entry.path, "hyperparameters.json")
        if not os.path.exists(hyper_file):
            continue
        try:
            with open(hyper_file, "r", encoding="utf-8") as hp_fp:
                stored_config = json.load(hp_fp)
        except (OSError, json.JSONDecodeError):
            continue

        try:
            stored_epochs = int(stored_config.get("epochs", 0))
        except (TypeError, ValueError):
            continue

        if any(stored_config.get(key, config[key]) != config[key] for key in compare_keys):
            continue

        match = ModelMatch(entry.path, stored_config)
        if stored_epochs == target_epochs:
            matches["exact"] = match
            break
        if stored_epochs < target_epochs and stored_epochs > best_lower_epochs:
            matches["lower"] = match
            best_lower_epochs = stored_epochs

    return matches

_TORCH_DETERMINISM_SET = False

def _set_random_seed(seed: tp.Optional[int]) -> None:
    """Set all relevant RNG seeds for reproducible training and sampling."""
    if seed is None:
        return
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    global _TORCH_DETERMINISM_SET
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)
    if hasattr(torch, "set_num_threads"):
        torch.set_num_threads(1)
    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "use_deterministic_algorithms") and not _TORCH_DETERMINISM_SET:
        try:
            torch.use_deterministic_algorithms(True)
        except RuntimeError as exc:  # pragma: no cover - hardware specific
            logging.warning("Unable to enforce deterministic torch algorithms: %s", exc)
        else:
            _TORCH_DETERMINISM_SET = True
    if _hf_set_seed is not None:
        _hf_set_seed(seed)


_CONFIG_DEFAULTS = {
    "batch_size": 8,
    "lr_scheduler_type": "constant",
    "warmup_ratio": 0.0,
    "weight_decay": 0.0,
    "gradient_accumulation_steps": 1,
    "temperature": 0.7,
    "sample_k": 50,
    "sample_max_length": 100,
    # Default training/sampling seed. Can be overridden via environment
    # variable BE_GREAT_SEED (or GREAT_SEED / SEED as fallbacks).
    "sample_device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "dataloader_num_workers": 0,
}
_REQUIRED_KEYS = ("model_type", "epochs", "learning_rate", "seed")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "apps" / "ehr" / "training_data"
MODELS_ROOT = BENCHMARK_ROOT / "results" / "models"
TRAINER_ROOT = BENCHMARK_ROOT / "results" / "trainer_runs"

def _prepare_config(hyperparameters: dict, store_model: bool) -> dict:
    config = dict(hyperparameters)
    for key, value in _CONFIG_DEFAULTS.items():
        config.setdefault(key, value)
    config.setdefault("store_model", store_model)
    config["store_model"] = bool(config["store_model"])
    # Resolve training seed: hyperparameters -> env override -> validate
    seed = config.get("seed")
    env_seed = os.getenv("BE_GREAT_SEED") or os.getenv("GREAT_SEED") or os.getenv("SEED")
    if env_seed is not None:
        seed = env_seed
    if seed is not None:
        try:
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid training seed {seed!r}") from exc
    config["seed"] = seed
    # Sampling uses the same seed unless explicitly provided
    sample_seed = config.get("sample_seed")
    if sample_seed is None:
        sample_seed = seed
    else:
        try:
            sample_seed = int(sample_seed)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid sample seed {sample_seed!r}") from exc
    config["sample_seed"] = sample_seed
    sample_device = config.get("sample_device", _CONFIG_DEFAULTS["sample_device"])
    if not isinstance(sample_device, str):
        raise ValueError(f"sample_device must be a string, got {sample_device!r}")
    config["sample_device"] = sample_device
    num_workers = config.get("dataloader_num_workers")
    try:
        num_workers = int(num_workers)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"dataloader_num_workers must be an integer, got {num_workers!r}") from exc
    if num_workers < 0:
        raise ValueError("dataloader_num_workers must be non-negative")
    config["dataloader_num_workers"] = num_workers

    missing = [key for key in _REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"Missing required hyperparameters: {missing}")
    return config

def has_trained_model(data_set_name: str, hyperparameters: dict, store_model: bool = True) -> bool:
    """Check if a trained model with generated samples already exists for ``hyperparameters``."""
    config = _prepare_config(hyperparameters, store_model)
    experiment_dir_path = TRAINER_ROOT / data_set_name
    config["experiment_dir"] = str(experiment_dir_path)
    model_dir = str(MODELS_ROOT / data_set_name)
    matches = _find_matching_models(model_dir, config)
    exact = matches["exact"]
    if exact is None:
        return False
    synthetic_path = Path(exact.path) / "synthetic_samples.csv"
    return synthetic_path.exists()


def _evaluate_and_persist_quality(
    data_set_name: str,
    real_data: pd.DataFrame,
    samples: pd.DataFrame,
    model_path: tp.Optional[str],
    config: dict,
) -> float:
    """Compute quality score for ``samples`` vs ``real_data`` and persist it if possible."""
    metadata = SingleTableMetadata()
    if data_set_name == 'adults_census_10_binned_data_train':
        metadata.add_column('age', sdtype='numerical')
        metadata.add_column('income', sdtype='categorical')
        metadata.add_column('workclass', sdtype='categorical')
    elif data_set_name == 'adults_census_15_binned_data_train':
        metadata.add_column('age', sdtype='numerical')
        metadata.add_column('workclass', sdtype='categorical')
        metadata.add_column('education', sdtype='categorical')
    elif data_set_name == 'adults_census_10_classical_data':
        metadata.add_column('age', sdtype='numerical')
        metadata.add_column('income', sdtype='categorical')
        metadata.add_column('workclass', sdtype='categorical')
    elif data_set_name == 'adults_census_15_classical_data':
        metadata.add_column('age', sdtype='numerical')
        metadata.add_column('workclass', sdtype='categorical')
        metadata.add_column('education', sdtype='categorical')
    else:
        raise ValueError(f"Unknown dataset name: {data_set_name}")

    quality_report = evaluate_quality(samples, real_data, metadata)
    score = quality_report.get_score()

    if model_path is not None:
        score_df = pd.DataFrame(
            [{"dataset": data_set_name, "model": config["model_type"], "quality_score": score}]
        )
        score_df.to_csv(os.path.join(model_path, "quality_scores.csv"), index=False)

    return score

def run_great(data_set_name, train_model=False, store_model=True, model_name="", hyperparameters=None):
    if hyperparameters is None:
        raise ValueError("hyperparameters must be provided")
    config = _prepare_config(hyperparameters, store_model)
    training_seed = config.get("seed")
    sample_seed = config.get("sample_seed")
    train_hparam_updates = {
        "lr_scheduler_type": config["lr_scheduler_type"],
        "learning_rate": config["learning_rate"],
        "warmup_ratio": config["warmup_ratio"],
        "weight_decay": config["weight_decay"],
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
        "dataloader_num_workers": config["dataloader_num_workers"],
    }
    if training_seed is not None:
        train_hparam_updates.update({"seed": training_seed, "data_seed": training_seed})
        _set_random_seed(training_seed)

    sys.path.append("..")

    data_path = DATA_ROOT / f"{data_set_name}.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    data = pd.read_csv(data_path)

    model_dir_path = MODELS_ROOT / data_set_name
    experiment_dir_path = TRAINER_ROOT / data_set_name
    os.makedirs(model_dir_path, exist_ok=True)
    os.makedirs(experiment_dir_path, exist_ok=True)

    model_dir = str(model_dir_path)
    experiment_dir = str(experiment_dir_path)
    config["experiment_dir"] = experiment_dir

    matches = _find_matching_models(model_dir, config) if train_model else {"exact": None, "lower": None}

    if train_model and matches["exact"] is not None:
        existing_model_path = matches["exact"].path
        synthetic_path = os.path.join(existing_model_path, "synthetic_samples.csv")
        quality_path = os.path.join(existing_model_path, "quality_scores.csv")

        if os.path.exists(synthetic_path):
            logging.info(
                "Skipping training for %s—synthetic samples already exist at %s",
                data_set_name,
                synthetic_path,
            )
            samples = pd.read_csv(synthetic_path)

            if os.path.exists(quality_path):
                try:
                    existing_scores = pd.read_csv(quality_path)
                    if not existing_scores.empty and "quality_score" in existing_scores.columns:
                        return float(existing_scores["quality_score"].iloc[-1])
                except Exception as exc:  # pragma: no cover - defensive logging
                    logging.warning("Unable to read existing quality score from %s: %s", quality_path, exc)

            return _evaluate_and_persist_quality(
                data_set_name, data, samples, model_path=existing_model_path, config=config
            )

        logging.info(
            "Exact hyperparameter match found for %s but no synthetic samples at %s. Regenerating.",
            data_set_name,
            synthetic_path,
        )

    model_path = None
    great: tp.Optional[GReaT] = None

    continued_from: tp.Optional[ModelMatch] = matches.get("lower") if train_model else None
    if continued_from is not None and not continued_from.config.get("store_model", True):
        logging.info(
            "Existing model for %s was saved with store_model=False; unable to resume training from %s.",
            data_set_name,
            continued_from.path,
        )
        continued_from = None

    if train_model:
        timestamp_utc = pd.Timestamp.now(tz="UTC")
        rng = np.random.default_rng(training_seed if training_seed is not None else None)
        model_name = (
            f"{config['model_type']}_{timestamp_utc.strftime('%Y%m%dT%H%M%SZ')}_"
            f"{rng.integers(0, 1_000_000):06d}"
        )

        if continued_from is not None:
            previous_epochs = int(continued_from.config.get("epochs", 0))
            total_epochs = int(config["epochs"])
            if previous_epochs >= total_epochs:
                logging.info(
                    "Found existing model for %s with %s epochs which already meets requested epochs %s.",
                    data_set_name,
                    previous_epochs,
                    config["epochs"],
                )
                score_path = os.path.join(continued_from.path, "quality_scores.csv")
                if os.path.exists(score_path):
                    try:
                        existing_scores = pd.read_csv(score_path)
                        if not existing_scores.empty and "quality_score" in existing_scores.columns:
                            return float(existing_scores["quality_score"].iloc[-1])
                    except Exception as exc:
                        logging.warning("Unable to read existing quality score from %s: %s", score_path, exc)
                return None

            logging.info(
                "Resuming training for %s: existing model at %s with %s epochs; targeting %s total epochs.",
                data_set_name,
                continued_from.path,
                previous_epochs,
                total_epochs,
            )
            great = GReaT.load_from_dir(continued_from.path)
            great.epochs = total_epochs
            great.batch_size = config["batch_size"]
            if not hasattr(great, "train_hyperparameters") or not isinstance(great.train_hyperparameters, dict):
                great.train_hyperparameters = {}
            great.train_hyperparameters.update(train_hparam_updates)
            experiment_dir = continued_from.config.get("experiment_dir", experiment_dir)
            config["experiment_dir"] = experiment_dir
            if hasattr(great, "experiment_dir"):
                great.experiment_dir = experiment_dir
            _configure_great_generation(great)
            _set_random_seed(training_seed)
            trainer = great.fit(data, resume_from_checkpoint=True)
        else:
            great = GReaT(
                config["model_type"],
                epochs=config["epochs"],
                batch_size=config["batch_size"],
                save_steps=2000,
                logging_steps=50,
                experiment_dir=experiment_dir,
                dataloader_pin_memory=False,
                **train_hparam_updates,
            )
            _configure_great_generation(great)
            _set_random_seed(training_seed)
            trainer = great.fit(data)

        model_path = os.path.join(model_dir, model_name)
        os.makedirs(model_path, exist_ok=True)

        if config.get("store_model", True):
            great.save(model_path)
        else:
            logging.info("Skipping model save because 'store_model' is False")

        log_history = trainer.state.log_history if getattr(trainer, "state", None) else []
        if log_history:
            filtered_records = []
            for record in log_history:
                if any(key in record for key in ("loss", "learning_rate")):
                    filtered_records.append(
                        {key: record.get(key) for key in ("loss", "learning_rate", "step", "epoch")}
                    )

            if filtered_records:
                loss_df = pd.DataFrame(filtered_records)
                loss_df.to_csv(os.path.join(model_path, "training_loss.csv"), index=False)

                plot_df = loss_df.dropna(subset=["loss"])
                if not plot_df.empty:
                    x_axis = plot_df["step"].fillna(pd.Series(range(len(plot_df)))).astype(float)
                    plt.figure(figsize=(10, 6))
                    plt.plot(x_axis, plot_df["loss"], label="Training Loss")
                    plt.xlabel("Step")
                    plt.ylabel("Loss")
                    plt.title("Training Loss Curve")
                    plt.grid(True, linestyle="--", alpha=0.3)
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(os.path.join(model_path, "training_loss.png"))
                    plt.close()

        hyperparams_payload = {
            "dataset": data_set_name,
            "model_name": model_name,
            "timestamp_utc": timestamp_utc.isoformat(),
            **config,
        }
        hyperparams_payload["seed"] = training_seed
        hyperparams_payload["sample_seed"] = sample_seed
        if continued_from is not None:
            hyperparams_payload["continued_from"] = continued_from.path
            hyperparams_payload["previous_epochs"] = int(continued_from.config.get("epochs", 0))
        with open(os.path.join(model_path, "hyperparameters.json"), "w", encoding="utf-8") as hp_file:
            json.dump(hyperparams_payload, hp_file, indent=2)

    elif model_name:
        model_path = os.path.join(model_dir, model_name)
        os.makedirs(model_path, exist_ok=True)
        great = GReaT.load_from_dir(model_path)
    else:
        raise ValueError("Either train_model must be True or model_name must be provided to load a model.")

    if great is None:
        raise RuntimeError("GReaT model was not initialized")

    _configure_great_generation(great)
    _set_random_seed(sample_seed)

    n_samples = len(data)
    samples = great.sample(
        n_samples,
        temperature=config["temperature"],
        k=config["sample_k"],
        max_length=config["sample_max_length"],
        device=config["sample_device"],
    )
    if model_path is not None:
        samples.to_csv(os.path.join(model_path, "synthetic_samples.csv"), index=False)

    return _evaluate_and_persist_quality(
        data_set_name, data, samples, model_path=model_path, config=config
    )

if __name__ == "__main__":
    
    epochs = 1
    data_set_names = ['adults_census_10_classical_data', 'adults_census_15_classical_data']
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    for seed in [36, 45, 55, 66, 78]:
        for data_set_name in data_set_names:    
            for lr in [1e-5, 3e-5, 7e-5]:
                for warmup in [0.0, 0.1]:
                    for weight_decay in [0.0, 0.01]:
                        for sample_max_length in [50, 100]:
                            for batch_size in [8]:   # Run batch size 4 on other Laptop
                                for sample_k in [50]:
                                    for temperature in [0.3, 0.5, 0.7]:
                                        hyperparameters = {
                                            "model_type": "distilgpt2",
                                            "epochs": epochs,
                                            "learning_rate": lr,
                                            "batch_size": batch_size,
                                            "lr_scheduler_type": "constant",
                                            "warmup_ratio": warmup,
                                            "weight_decay": weight_decay,
                                            "gradient_accumulation_steps": 1,
                                            "temperature": temperature,
                                            "sample_k": sample_k,
                                            "sample_max_length": sample_max_length,
                                            "seed": seed,
                                            "sample_seed": seed
                                        }
                                        try:
                                            config_for_check = _prepare_config(hyperparameters, store_model=False)
                                            config_for_check["experiment_dir"] = str(TRAINER_ROOT / data_set_name)
                                            matches = _find_matching_models(
                                                str(MODELS_ROOT / data_set_name), config_for_check
                                            )
                                            exact_path = Path(matches["exact"].path) if matches["exact"] else None
                                            synthetic_exists = bool(
                                                exact_path and (exact_path / "synthetic_samples.csv").exists()
                                            )
                                            quality_exists = bool(
                                                synthetic_exists and (exact_path / "quality_scores.csv").exists()
                                            )

                                            if synthetic_exists and quality_exists:
                                                logging.info(
                                                    "Skipping %s with hyperparameters %s because synthetic samples and quality score already exist",
                                                    data_set_name,
                                                    hyperparameters,
                                                )
                                                continue
                                            if synthetic_exists and not quality_exists:
                                                logging.info(
                                                    "Synthetic samples exist for %s with hyperparameters %s — computing quality score.",
                                                    data_set_name,
                                                    hyperparameters,
                                                )
                                            else:
                                                logging.info(
                                                    "Running GReaT with hyperparameters: %s on dataset: %s",
                                                    hyperparameters,
                                                    data_set_name,
                                                )
                                            score = run_great(
                                                data_set_name,
                                                train_model=True,
                                                store_model=False,
                                                model_name="",
                                                hyperparameters=hyperparameters,
                                            )
                                            if score is not None:
                                                logging.info(
                                                    "Finished %s with hyperparameters %s — quality_score=%.4f",
                                                    data_set_name,
                                                    hyperparameters,
                                                    score,
                                                )
                                            else:
                                                logging.info(
                                                    "Finished %s with hyperparameters %s",
                                                    data_set_name,
                                                    hyperparameters,
                                                )
                                        except Exception:
                                            # Log full stack trace but continue with the next configuration
                                            logging.exception(
                                                "Configuration failed for dataset %s with hyperparameters %s. Continuing...",
                                                data_set_name,
                                                hyperparameters,
                                            )
