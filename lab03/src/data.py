"""Official Fashion-MNIST, exact lab transforms, fixed disjoint split."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms


def load_data(root="data", seed=42, download=True, indices_path=None):
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    # Official upstream GitHub mirror; torchvision verifies the resource MD5s.
    datasets.FashionMNIST.mirrors = [
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"]
    whole = datasets.FashionMNIST(root, train=True, download=download, transform=transform)
    test = datasets.FashionMNIST(root, train=False, download=download, transform=transform)
    order = torch.randperm(60_000, generator=torch.Generator().manual_seed(seed))
    train_idx, val_idx = order[:55_000], order[55_000:]
    assert len(set(train_idx.tolist()).intersection(val_idx.tolist())) == 0
    if indices_path:
        path = Path(indices_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, train=train_idx.numpy(), validation=val_idx.numpy())
    split_hash = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    return Subset(whole, train_idx.tolist()), Subset(whole, val_idx.tolist()), test, split_hash


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    train, val, test, checksum = load_data(args.data_dir)
    print(f"Ready: train={len(train)}, validation={len(val)}, test={len(test)}; split={checksum}", flush=True)
