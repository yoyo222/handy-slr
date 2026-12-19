# Research: measuring and repairing a few-shot sign recognizer

Handy recognizes a sign after seeing it twice, by matching hand-landmark embeddings with dynamic time warping. This report covers my study of that pipeline (July to September 2026). I built an evaluation harness for it, found where it fails, and changed one thing at a time with a measurement after each change.

| Change | Measured effect |
|---|---|
| Pose hold for failed hand detections | 5-way 1-shot accuracy **44.1% → 52.7%** |
| DBA prototype per sign | **4.6× faster** matching at 80 signs |
| Batched Soft-DTW training loss | Training epoch **51 min → 67 s**; the loss alone runs over 150× faster than the per-pair loop |
| L2-normalized embeddings with Soft-DTW fine-tuning | 10-way 5-shot on unseen signs **67.1% → 76.1%** |
| Per-user threshold calibration | Continuous-signing WER **279.8% → 83.1%**, no hand tuning |

Code: [`experiments/`](experiments/). Raw numbers: [`results/`](results/). Figures: [`figures/make_figures.py`](figures/make_figures.py).

## Setup

**Data.** WLASL (American Sign Language, isolated signs), with landmarks extracted by MediaPipe exactly as the app does it. The 85 glosses with at least 10 recordings are split *class-disjoint* into 45 base and 40 novel classes (`SPLIT_SEED = 42`), so evaluation signs are never seen in training. This matches how the app is used: people register signs the model has never seen.

**Protocol.** N-way K-shot episodes: K recordings per sign are registered, and 5 queries per sign are classified. Each number is the mean of 1,000 episodes. The 95% confidence interval is about ±0.8 points for 1-shot and ±0.35 to 0.55 for 5-shot, so differences under one point are not claimed.

**Leakage check.** The original fine-tuning set overlapped the evaluation split: 29 of the 40 novel classes had been trained on. Every fine-tuned result below is therefore reported on `clean11`, the 11 novel classes outside the WLASL top-100, which no checkpoint has seen. The canonical lists are in [`results/novel_classes.json`](results/novel_classes.json).

## 1. Failed hand detections

MediaPipe found no hand in 38% of frames. The original preprocessing zero-filled those frames, which puts all 21 landmarks at the origin. That "ghost pose" aligns cheaply with almost any prototype and corrupts matching.

The fix has three parts. The last detected pose is held for up to five frames. A window where both hands stay missing is dropped. A per-frame presence mask is stored with every recording, so downstream code can tell "no hand" from a real pose.

![Accuracy with zero-filled versus held poses](figures/fig_detection.png)

Accuracy rises by 8.6, 7.0 and 5.0 points.

## 2. Matching cost

Matching compares a query against every registered recording, so its cost is O(N·K) in signs and recordings per sign. Replacing a sign's K recordings with a single DTW barycenter (DBA) makes it O(N).

![Matching time per query by vocabulary size](figures/fig_latency.png)

At 80 signs, matching drops from 108 ms to 23 ms per query. The cost is 4 to 5 points of accuracy (5-way 5-shot 66.6% → 61.3%). A medoid, one real recording chosen as representative, loses the same amount. So the loss comes from collapsing to one prototype, not from how the prototype is averaged, which points at the embedding space rather than at DBA.

## 3. Continuous signing

Isolated accuracy says nothing about signing in a stream. I built a benchmark that replays the app's own decoding loop over synthetic streams: 100 streams of 8 signs each, against 40 registered signs. It reports word error rate split into substitutions, deletions and insertions.

![Word error rate by decoder setting](figures/fig_continuous.png)

The shipped threshold of 0.9 never rejected anything. The true-class cost averaged 0.35 against 0.17 for the best wrong class, so the decoder emitted a sign for every window and WER reached 280%, mostly insertions. A hand-tuned threshold, plus a debounce that waits for three consecutive 10-frame chunks to agree, brings it under 100%.

Exact sequence match stays at **0%** in every setting. DBA's lower WER comes from emitting less, which is visible as deletions. Continuous recognition is not solved by this pipeline (see [What does not work](#what-does-not-work)).

## 4. Calibrating the threshold per user

The right no-match threshold depends on the prototype strategy, so a constant cannot work. Instead each registered recording is scored against the other recordings of its own sign (leave-one-out), and the threshold is a quantile of those genuine scores.

![Distribution of leave-one-out scores and the fitted thresholds](figures/fig_calibration.png)

At the median, calibration reproduces the hand-tuned value without being told it (0.343 vs 0.35). For DBA it finds a higher threshold (0.45), which lowers WER from 87.6% to 83.1% and removes the deletion bias. The app now recalibrates whenever a sign is added or removed.

## 5. Training on unseen signs

Fine-tuning with the original loss made transfer to unseen signs *worse* in every setting. Two problems were behind it.

- **Speed.** A Soft-DTW loss needs a dynamic program per pair of sequences. I batched it on the GPU, so a full γ sweep runs in half a day on one RTX 3060 instead of needing a cluster. [`soft_dtw.py`](experiments/soft_dtw.py) checks the gradients numerically and checks that γ → 0 reproduces hard DTW.
- **A degenerate solution.** Training loss fell steadily while accuracy collapsed (hard DTW: 53% → 22%). The loss's attraction term can be minimized by shrinking the whole embedding scale, so the model learned to do that. Projecting every embedding frame onto the unit sphere removes that solution.

![Accuracy on unseen signs before and after fine-tuning](figures/fig_transfer.png)

With L2 normalization, Soft-DTW fine-tuning (γ = 0.1) improves all three settings on `clean11` by 4.2, 5.2 and 8.9 points. The L2 control (normalization at evaluation only) moves accuracy by at most half a point, so the gain comes from training. Transfer kept improving up to 30 epochs, while validation accuracy peaked at epoch 8. Validation on base classes is therefore not a reliable way to pick checkpoints for unseen signs.

## What does not work

These limits apply to every number above:

- **Continuous recognition is unsolved.** Exact sequence match is 0%.
- **Synthetic streams** join isolated clips and do not reproduce coarticulation between signs.
- **Signer overlap.** WLASL has repeated signers, and no signer-disjoint split was run.
- **`clean11` is small.** Ten-way episodes draw nearly the same classes every time, so the intervals understate class-level uncertainty.
- **One seed** (42) for training; no multi-seed averages.

Reading the code closely explains the continuous result. These are structural limits, not tuning problems:

1. The app cuts the stream into fixed, non-overlapping 30-frame windows, and partial DTW must fit the whole prototype inside one window. A sign that crosses a window edge cannot match, and longer signs get compressed.
2. The encoder is non-causal and restarts on every window, so edge frames are embedded differently from the same motion mid-window. Nothing carries over between windows.
3. Training cuts streams at the true sign boundaries and classifies each segment. At inference there are no boundaries, so the model never learns to segment.

I am now working on recognition in continuous signing, where these limits matter most.

## Reproducing

[`experiments/README.md`](experiments/README.md) has the commands for preprocessing, evaluation, training and the benchmarks, plus a map of the result files. WLASL is not redistributed here; get it from its [maintainers](https://dxli94.github.io/WLASL/). Fine-tuned checkpoints are not published. The app ships with the original encoder.

The text and figures in this folder are licensed under CC BY 4.0 ([LICENSE](LICENSE)). The code is Apache 2.0, like the rest of the repository.
