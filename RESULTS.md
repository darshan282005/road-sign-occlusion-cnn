# Results: Occlusion-Aware Road Sign CNN

**Setup:** GTSRB, 43 classes, 48x48 inputs, 15 epochs (AdamW + OneCycle), synthetic occlusion
(leaves, mud, graffiti; 10-50% coverage) on 50% of samples. Evaluated on the official GTSRB
test set (12,630 images, occlusion applied deterministically) at threshold 0.5.

## Sign classification

| Subset | Accuracy |
|---|---|
| All test images | 86.9% |
| Clean (not occluded) | 98.5% |
| Occluded | 75.7% |

Occlusion costs ~23 points of classification accuracy. This is why detecting occlusion matters:
the classification head is clearly less reliable on exactly the images the occlusion head flags.

## Occlusion detection (positive class = occluded)

| Metric | Value |
|---|---|
| Precision | 0.9994 |
| Recall | 0.9989 |
| F1 | 0.9991 |
| PR-AUC | 0.9999 |
| Missed occlusions (FN) | 7 of 6,412 |
| False alarms (FP) | 4 of 6,218 |

Training curve: validation sign accuracy rose from 16.6% (epoch 1) to 91.9% (epoch 15) and
occlusion recall stayed at ~0.99+ from epoch 4 onward.

## Occlusion recall by covered area (earlier 5-epoch run at the strict threshold)

Small occlusions are the hardest: recall was 0.72 for <20% coverage vs 0.99+ for >30%.
In the 15-epoch run at the strict threshold it was 0.66 (<20%) vs 0.997 (40-55%).

## Limitations

1. **Synthetic occlusion.** Occluders are flat, high-contrast shapes, so detecting them is
   easier than real dirt, snow, rain or foliage. Near-perfect detection here will not transfer
   one-to-one to real roads.
2. **Safety threshold.** The first version picked the highest threshold reaching 95% recall on
   validation. Because probabilities saturate near 0/1, it chose 0.9999 and *lost* recall on the
   test set (0.944, 359 misses) versus the default 0.5 (0.9989, 7 misses). It is now capped at 0.5
   (`pick_safety_threshold` in `train.py`), so a safety threshold can only make flagging easier.
3. **Validation leakage.** GTSRB train images come in 30-frame tracks per physical sign; the
   random train/val split shares tracks, so validation numbers are optimistic. Test numbers are
   from the official, separate test split.
4. **Small occlusions** (<20% of the sign) are detected less reliably.

## Possible next steps

- More realistic occluders (shading, transparency, real leaf/mud textures).
- Split validation by sign track; calibrate probabilities (temperature scaling).
- Use the occlusion probability to trigger a "low confidence" response downstream.
