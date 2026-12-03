"""Train and evaluate the dual-head road-sign occlusion CNN.

Usage:
    python train.py --data-dir ./data --epochs 15
    python train.py --smoke-test            # tiny synthetic run, no download
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support)
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from dataset import OccludedSignDataset
from model import OcclusionAwareCNN

NUM_CLASSES = 43
COVERAGE_BINS = [(0.0, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.55)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--occ-weight", type=float, default=1.0, help="weight of occlusion loss")
    p.add_argument("--recall-target", type=float, default=0.99,
                   help="min occlusion recall used to pick the safety threshold on validation")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--smoke-test", action="store_true", help="run on tiny synthetic data")
    return p.parse_args()


def build_loaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader, DataLoader]:
    if args.smoke_test:
        fake = lambda n: datasets.FakeData(n, (3, 64, 64), NUM_CLASSES)
        train_base, val_base, test_base = fake(256), fake(64), fake(64)
        args.epochs, args.num_workers = 2, 0
    else:
        full = datasets.GTSRB(args.data_dir, split="train", download=True)
        test_base = datasets.GTSRB(args.data_dir, split="test", download=True)
        # NB: GTSRB training images come in 30-frame tracks of the same physical sign;
        # a random split leaks near-duplicates between train/val. The official test
        # set (used for the final report) is unaffected.
        perm = np.random.default_rng(args.seed).permutation(len(full))
        cut = int(0.9 * len(full))
        train_base, val_base = Subset(full, perm[:cut]), Subset(full, perm[cut:])

    def loader(base, train, shuffle):
        ds = OccludedSignDataset(base, train=train, seed=args.seed)
        return DataLoader(ds, args.batch_size, shuffle=shuffle, num_workers=args.num_workers,
                          pin_memory=torch.cuda.is_available(), persistent_workers=args.num_workers > 0)

    return loader(train_base, True, True), loader(val_base, False, False), loader(test_base, False, False)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, np.ndarray]:
    """Run the model over a loader and collect predictions and targets."""
    model.eval()
    out = {k: [] for k in ("cls_pred", "cls_true", "occ_prob", "occ_true", "coverage")}
    for x, y, occ, cov in loader:
        cls_logits, occ_logits = model(x.to(device))
        out["cls_pred"].append(cls_logits.argmax(1).cpu())
        out["cls_true"].append(y)
        out["occ_prob"].append(torch.sigmoid(occ_logits).cpu())
        out["occ_true"].append(occ)
        out["coverage"].append(cov)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def pick_safety_threshold(occ_true: np.ndarray, occ_prob: np.ndarray, recall_target: float) -> float:
    """Highest threshold whose recall >= target, but never stricter than 0.5.

    The cap matters because the model's probabilities saturate near 0 and 1: the
    unconstrained choice can land at e.g. 0.9999 and generalise worse to unseen data
    than the default. A safety threshold should only ever make flagging *easier*.
    """
    _, recall, thresholds = precision_recall_curve(occ_true, occ_prob)
    ok = np.where(recall[:-1] >= recall_target)[0]
    return min(0.5, float(thresholds[ok[-1]])) if len(ok) else 0.5


def summarise(preds: Dict[str, np.ndarray], threshold: float) -> Dict[str, float]:
    occ_hat = (preds["occ_prob"] >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(preds["occ_true"], occ_hat, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(preds["occ_true"], occ_hat, labels=[0, 1]).ravel()
    occluded = preds["occ_true"] == 1
    return {
        "threshold": threshold,
        "cls_acc_all": float((preds["cls_pred"] == preds["cls_true"]).mean()),
        "cls_acc_clean": float((preds["cls_pred"] == preds["cls_true"])[~occluded].mean()),
        "cls_acc_occluded": float((preds["cls_pred"] == preds["cls_true"])[occluded].mean()),
        "occ_precision": float(p), "occ_recall": float(r), "occ_f1": float(f1),
        "occ_pr_auc": float(average_precision_score(preds["occ_true"], preds["occ_prob"])),
        "missed_occlusions_fn": int(fn), "false_alarms_fp": int(fp), "tp": int(tp), "tn": int(tn),
    }


def recall_by_coverage(preds: Dict[str, np.ndarray], threshold: float) -> Dict[str, float]:
    """Recall of the occlusion detector per occluded-area bin (hard cases = small coverage)."""
    hat = preds["occ_prob"] >= threshold
    result = {}
    for lo, hi in COVERAGE_BINS:
        m = (preds["occ_true"] == 1) & (preds["coverage"] >= lo) & (preds["coverage"] < hi)
        if m.any():
            result[f"{lo:.0%}-{hi:.0%}"] = float(hat[m].mean())
    return result


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl, val_dl, test_dl = build_loaders(args)

    model = OcclusionAwareCNN(NUM_CLASSES).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, epochs=args.epochs,
                                                    steps_per_epoch=len(train_dl))
    cls_loss_fn, occ_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05), nn.BCEWithLogitsLoss()

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    best_pr_auc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y, occ, _ in train_dl:
            x, y, occ = x.to(device), y.to(device), occ.to(device)
            cls_logits, occ_logits = model(x)
            loss = cls_loss_fn(cls_logits, y) + args.occ_weight * occ_loss_fn(occ_logits, occ)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            scheduler.step()
            running += loss.item() * x.size(0)

        val = summarise(predict(model, val_dl, device), 0.5)
        print(f"epoch {epoch:02d} loss {running / len(train_dl.dataset):.4f} | "
              f"val cls_acc {val['cls_acc_all']:.3f} occ P {val['occ_precision']:.3f} "
              f"R {val['occ_recall']:.3f} PR-AUC {val['occ_pr_auc']:.3f}")
        if val["occ_pr_auc"] > best_pr_auc:
            best_pr_auc = val["occ_pr_auc"]
            torch.save(model.state_dict(), out_dir / "best.pt")

    # ---- Final evaluation: threshold chosen on validation, reported on test ----
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    safety_thr = pick_safety_threshold(*(lambda p: (p["occ_true"], p["occ_prob"]))(predict(model, val_dl, device)),
                                       args.recall_target)
    test_preds = predict(model, test_dl, device)
    report = {
        "default_threshold_0.5": summarise(test_preds, 0.5),
        f"safety_threshold_recall>={args.recall_target}": summarise(test_preds, safety_thr),
        "recall_by_coverage_at_safety_threshold": recall_by_coverage(test_preds, safety_thr),
    }
    (out_dir / "test_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
