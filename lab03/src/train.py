"""Run the complete five-epoch Lab 3 experiment; no synthetic metrics."""
import argparse
import csv
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torchvision
import yaml
from torch import nn
from torch.utils.data import DataLoader
from data import load_data
from models import build_model

HERE = Path(__file__).resolve().parent.parent


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
    return {"loss": total_loss / count, "accuracy": correct / count,
            "correct": correct, "samples": count}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def benchmark(model, images, device):
    model.eval()
    result = {}
    for batch, runs, warmup in [(1, 100, 25), (128, 20, 10)]:
        x = images[:batch].to(device).contiguous()
        for _ in range(warmup):
            model(x)
        sync(device)
        times = []
        for _ in range(runs):
            sync(device)
            start = time.perf_counter_ns()
            model(x)
            sync(device)
            times.append((time.perf_counter_ns() - start) / 1e6)
        result[str(batch)] = {
            "runs": runs, "warmup": warmup, "median_ms": statistics.median(times),
            "p10_ms": float(np.percentile(times, 10)),
            "p90_ms": float(np.percentile(times, 90)), "samples_ms": times,
            "median_per_image_ms": statistics.median(times) / batch}
    return result


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    results_dir = args.results_dir
    models_dir = results_dir / "models"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    train, val, test, split_hash = load_data(args.data_dir, args.seed,
                                indices_path=results_dir / "split_indices.npz")
    val_loader = DataLoader(val, batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=128, shuffle=False, num_workers=0)
    images = torch.stack([test[i][0] for i in range(128)])
    environment = {"python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "machine": platform.machine(),
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "device": str(device), "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(), "dtype": "float32",
        "seed": args.seed, "deterministic_algorithms": True,
        "train_samples": len(train), "validation_samples": len(val), "test_samples": len(test),
        "split_sha256": split_hash, "epochs": args.epochs, "batch_size": 128,
        "optimizer": "Adam", "learning_rate": 0.001, "num_workers": 0,
        "selection_rule": "Best validation accuracy; test set is not used for selection",
        "attention_positional_encoding": False,
        "timing_scope": "model forward only; preloaded tensors; inference_mode; warmed up"}
    (results_dir / "environment.json").write_text(json.dumps(environment, indent=2))
    metrics_path = results_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for name in args.models:
        seed_everything(args.seed)
        loader = DataLoader(train, batch_size=128, shuffle=True, num_workers=0,
                           generator=torch.Generator().manual_seed(args.seed))
        model = build_model(name).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        history, best_val, best_epoch = [], -1.0, 0
        print(f"START {name}: {sum(p.numel() for p in model.parameters()):,} params", flush=True)
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss, correct, count = 0.0, 0, 0
            start = time.perf_counter()
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
                count += len(y)
            sync(device)
            train_seconds = time.perf_counter() - start
            validation = evaluate(model, val_loader, device)
            row = {"epoch": epoch, "train_loss": total_loss/count,
                   "train_accuracy": correct/count, "validation_loss": validation["loss"],
                   "validation_accuracy": validation["accuracy"], "train_seconds": train_seconds}
            history.append(row)
            checkpoint = {"model_name": name, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
                "history": history, "config": environment}
            if validation["accuracy"] > best_val:
                best_val, best_epoch = validation["accuracy"], epoch
                torch.save(checkpoint, models_dir / f"{name}_best.pt")
            print(f"{name} epoch {epoch}/{args.epochs}: train={correct/count:.4f}, "
                  f"val={validation['accuracy']:.4f}, time={train_seconds:.1f}s", flush=True)
        torch.save(checkpoint, models_dir / f"{name}_final.pt")
        final_test = evaluate(model, test_loader, device)
        # Save inference-only state for next labs, independent of the optimiser.
        torch.save({"model_name": name, "model_state_dict": model.state_dict(),
                    "epoch": args.epochs, "config": environment},
                    models_dir / f"{name}_inference.pt")
        latency = benchmark(model, images, device)
        row = {"name": name, "parameters": sum(p.numel() for p in model.parameters()),
               "history": history, "best_validation_accuracy": best_val,
               "best_validation_epoch": best_epoch, "test": final_test, "latency": latency,
               "inference_checkpoint_bytes": (models_dir/f"{name}_inference.pt").stat().st_size}
        metrics[name] = row
        metrics_path.write_text(json.dumps(metrics, indent=2))
        print(f"DONE {name}: test={final_test['accuracy']:.4f}, "
              f"latency b1={latency['1']['median_ms']:.4f}ms, "
              f"b128={latency['128']['median_ms']:.4f}ms", flush=True)
    with (results_dir / "training_history.csv").open("w", newline="") as f:
        fields = ["model"] + list(next(iter(metrics.values()))["history"][0])
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name, result in metrics.items():
            for row in result["history"]:
                writer.writerow({"model": name, **row})
    best = max(metrics, key=lambda n: metrics[n]["best_validation_accuracy"])
    (results_dir / "best_model.json").write_text(json.dumps({
        "name": best, "checkpoint": os.path.relpath(models_dir / f"{best}_best.pt", HERE),
        "validation_accuracy": metrics[best]["best_validation_accuracy"],
        "epoch": metrics[best]["best_validation_epoch"], "selected_using": "validation only"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    args.seed = config["seed"]
    args.epochs = config["training"]["epochs"]
    args.models = config["models"]
    args.device = config["execution"]["device"]
    args.threads = config["execution"]["threads"]
    args.data_dir = str((HERE / config["paths"]["data"]).resolve())
    args.results_dir = (HERE / config["paths"]["results"]).resolve()
    run(args)
