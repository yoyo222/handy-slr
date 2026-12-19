# Experiments

Code behind [the research report](../README.md). Every command runs from the repository root, with the server's Python environment active (see the main README).

| Script | Purpose |
|---|---|
| `preprocess_wlasl.py` | WLASL videos → landmark `.npy` files and per-frame presence masks, using the app's own MediaPipe settings |
| `eval_harness.py` | N-way K-shot evaluation on the class-disjoint split |
| `eval_sweep.py` | Transfer evaluation of fine-tuned checkpoints on `novel40` and `clean11` |
| `train_wlasl.py` | Fine-tuning with hard DTW or Soft-DTW loss |
| `soft_dtw.py` | Batched Soft-DTW (CUDA or CPU); running the file runs its tests |
| `dba.py` | DTW barycenter averaging and medoid prototypes |
| `continuous_bench.py` | Replays the app's decoder over synthetic continuous streams and reports WER |
| `latency_bench.py` | Matching time by vocabulary size |
| `baselines.py` | Published WLASL numbers from prior work, for context |
| `few_shot_eval.py` | The first, simpler evaluation script (superseded by `eval_harness.py`) |

## Data

WLASL is not redistributed. Get `WLASL_v0.3.json` and the videos from <https://dxli94.github.io/WLASL/> under its terms. Some video links have rotted, so class counts can differ slightly between downloads.

```bash
python research/experiments/preprocess_wlasl.py \
    --json data/wlasl/WLASL_v0.3.json \
    --raw_videos data/wlasl/raw_videos \
    --out research/experiments/wlasl_landmarks_v2
```

`data/` and the landmark folders are gitignored.

The reported results used landmarks extracted with MediaPipe 0.10.9, which has since been removed from PyPI. The server now pins 0.10.21. On the demo video, the two versions detect the same hands in 158 of 159 frames, and their landmarks differ by 0.0006 of the image size on average. Re-extracted landmarks may still shift results slightly.

## Two things to know before comparing numbers

- **`v1` vs `v2` landmarks.** `v1` zero-fills frames with no detected hand. `v2` holds the last pose and is the default. Use `v1` only to show the size of that bug.
- **`novel40` vs `clean11`.** The original fine-tuning set covered 29 of the 40 novel classes. `clean11` removes the WLASL top-100 and is the only fair measure of transfer for fine-tuned checkpoints.

## Commands

Few-shot evaluation (`--prototype_strategy`: `per_recording`, `medoid` or `dba`):

```bash
python research/experiments/eval_harness.py --n_way 5 --k_shot 1 --n_episodes 1000 \
    --prototype_strategy per_recording
```

Fine-tuning with the final recipe. `--normalize l2` is required: without it the loss collapses the embedding scale. Always pass `--tag`, or runs overwrite each other's checkpoints.

```bash
python research/experiments/train_wlasl.py --loss soft --gamma 0.1 --normalize l2 --tag myrun
bash research/experiments/run_gamma_sweep.sh     # γ sweep plus a hard-DTW control
```

Continuous benchmark with a calibrated threshold (`--auto_threshold Q` fits it from leave-one-out scores; use 0.5):

```bash
python research/experiments/continuous_bench.py --strategy dba --auto_threshold 0.5 --debounce 3 --trim_blank
```

Latency, and the Soft-DTW tests:

```bash
python research/experiments/latency_bench.py --class_counts 5,10,20,40,80
python research/experiments/soft_dtw.py
```

Figures for the report:

```bash
python research/figures/make_figures.py
```

## Result files (`research/results/`)

| File | Contents |
|---|---|
| `results_baseline.json` | `v1` / `v2` / presence penalty / early fine-tuned checkpoints |
| `results_prototype_v2.json` | Prototype strategies on `v2` |
| `results_medoid.json` | Medoid prototypes |
| `results_ft_transfer.json` | Fine-tuned checkpoints on `novel40` and `clean11` |
| `results_continuous.json` | Continuous benchmark configurations |
| `results_latency.json` | Matching time by vocabulary size |
| `calibration_scores.json` | Leave-one-out scores behind the calibration figure |
| `novel_classes.json` | Canonical `novel40` / `clean11` / `leaked29` / `top100` lists |
| `training_histories/` | Per-epoch training logs |

Result rows record checkpoint paths as they were when the experiment ran (for example `server/model/weights.h5`, now `server/handy/weights.pt`).
