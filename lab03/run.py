#!/usr/bin/env python3
"""Run the configured Lab 3 experiment and rebuild its saved evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent


def validate_config(config: dict) -> None:
    """Keep the submitted protocol literal while allowing execution settings."""
    if not isinstance(config, dict):
        raise ValueError("The YAML configuration must be a mapping.")
    expected_sections = {
        "seed", "data", "models", "training", "execution", "benchmark", "paths"
    }
    if set(config) != expected_sections:
        raise ValueError(f"Configuration keys must be {sorted(expected_sections)}.")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a non-negative integer.")
    fixed_sections = {
        "data": {
            "name": "FashionMNIST", "train_samples": 55000,
            "validation_samples": 5000, "test_samples": 10000,
            "mean": [0.2860], "std": [0.3530],
        },
        "training": {
            "epochs": 5, "batch_size": 128, "optimizer": "Adam",
            "learning_rate": 0.001, "num_workers": 0,
        },
        "benchmark": {
            "batch_sizes": [1, 128], "runs": [100, 20], "warmup": [25, 10],
        },
    }
    for section, expected in fixed_sections.items():
        values = config[section]
        if not isinstance(values, dict) or set(values) != set(expected):
            raise ValueError(f"{section} must contain exactly {sorted(expected)}.")
        for key, value in expected.items():
            if values[key] != value:
                raise ValueError(f"{section}.{key} must be {value!r} for Lab 3.")
    if config["models"] != ["mlp", "cnn", "attention"]:
        raise ValueError("models must be [mlp, cnn, attention].")
    execution = config["execution"]
    if not isinstance(execution, dict) or set(execution) != {
        "device", "threads", "interop_threads", "dtype", "deterministic_algorithms"
    }:
        raise ValueError("execution keys do not match the documented configuration.")
    if execution["device"] not in {"cpu", "cuda", "mps"}:
        raise ValueError("execution.device must be cpu, cuda or mps.")
    if type(execution["threads"]) is not int or execution["threads"] < 1:
        raise ValueError("execution.threads must be a positive integer.")
    for key, expected in {
        "interop_threads": 1, "dtype": "float32", "deterministic_algorithms": True
    }.items():
        if execution[key] != expected:
            raise ValueError(f"execution.{key} must be {expected!r}.")
    paths = config["paths"]
    if not isinstance(paths, dict) or set(paths) != {"data", "results"}:
        raise ValueError("paths must contain data and results.")
    if any(not isinstance(value, str) or not value.strip() for value in paths.values()):
        raise ValueError("paths.data and paths.results must be non-empty strings.")


def resolved_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_manifest(config: dict, config_path: Path, analysis_only: bool) -> None:
    results = resolved_path(config["paths"]["results"])
    environment_path = results / "environment.json"
    sources = [ROOT / "run.py", ROOT / "config.yaml", ROOT / "requirements.txt"]
    sources.extend(sorted((ROOT / "src").glob("*.py")))
    try:
        recorded_config = str(config_path.relative_to(ROOT))
    except ValueError:
        recorded_config = str(config_path)
    manifest = {
        "config": config,
        "config_file": recorded_config,
        "config_sha256": sha256(config_path),
        "last_action": "analysis_only" if analysis_only else "training_and_analysis",
        "environment": json.loads(environment_path.read_text(encoding="utf-8")),
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in sources if path.is_file()
        },
    }
    (results / "config_resolved.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--analysis-only", action="store_true",
                        help="Rebuild costs, tables, figures and report without retraining.")
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    script_names = ["analyze.py"] if args.analysis_only else ["train.py", "analyze.py"]
    for name in script_names:
        script = ROOT / "src" / name
        if not script.is_file():
            raise FileNotFoundError(f"Required source module is missing: {script}")
        print(f"Lab 3: running {name} with {config_path.name}", flush=True)
        subprocess.run(
            [sys.executable, str(script), "--config", str(config_path)],
            cwd=ROOT, check=True,
        )
    save_manifest(config, config_path, args.analysis_only)
    print(f"Evidence: {resolved_path(config['paths']['results'])}", flush=True)
    print(f"Report: {ROOT / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
