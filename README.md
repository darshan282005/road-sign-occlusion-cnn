# Occlusion-Aware Road Sign CNN

Dual-head PyTorch CNN trained on GTSRB with synthetic occlusion (leaves, mud, graffiti).

| File | Purpose |
|---|---|
| `occlusion.py` | Procedural occluders + `SignOccluder` (target coverage 10-50%) |
| `dataset.py` | Wraps any (PIL, label) dataset; returns `(image, class, is_occluded, coverage)` |
| `model.py` | Shared conv backbone -> `class_head` (43 logits) + `occlusion_head` (1 logit) |
| `train.py` | Training, threshold selection, evaluation report |

## Run

```bash
pip install torch torchvision scikit-learn pillow numpy
python train.py --smoke-test           # fast check, synthetic data, no download
python train.py --data-dir ./data --epochs 15
```

Outputs `checkpoints/best.pt` (best val occlusion PR-AUC) and `checkpoints/test_report.json`.

## Design notes

- **Loss**: `CrossEntropy(class) + w * BCEWithLogits(occlusion)`; `--occ-weight` sets `w`.
- **Occlusion labels**: 50% of samples are occluded. Training re-samples occlusion each epoch;
  val/test occlusion is seeded per index, so metrics are reproducible.
- **Augmentation order**: affine/colour jitter hits the clean sign first, then the occluder is
  pasted, so the obstruction stays crisp like a real one.
- **Safety threshold**: the occlusion threshold is chosen on the *validation* set as the highest
  value reaching `--recall-target` (default 0.99) recall, capped at 0.5 so it can only make
  flagging easier, then reported on the test set. A missed occlusion is costlier than a false alarm.
- **Results**: see `RESULTS.md` (86.9% sign accuracy, occlusion precision 0.999 / recall 0.999).
- **Metrics**: occlusion precision/recall/F1/PR-AUC, FN/FP counts, classification accuracy on
  clean vs occluded subsets, and occlusion recall binned by occluded area.

## Caveats

- Occlusion is synthetic; real-world leaves/mud/snow differ. Treat results as a proxy.
- GTSRB train images come in 30-frame tracks per physical sign, so a random val split leaks
  near-duplicates. Test metrics (official test split) are unaffected; for cleaner validation,
  split by track ID.
- The smoke test uses random-noise images, so its accuracy numbers are meaningless; it only
  verifies the pipeline runs.
