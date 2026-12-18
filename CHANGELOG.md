# Changelog

## 2026-12-18

### Added
- `AGENTS.md` (and `CLAUDE.md`, which imports it): a short guide for coding agents covering mode,
  `--num_points`, label remapping and the usual causes of misleading scores.
- `scripts/predict.py` prints a note when a global-mode model is loaded, because each sample then covers
  the whole bridge and `--num_points` matters for long bridges. The default stays 4096 (the training
  size); the released window-mode checkpoint already covers long bridges with overlapping 10 m windows.

## 2026-12-12 (merged into `main` on 2026-12-18)

### Added
- `scripts/predict.py --num_points N`: number of points per network sample at inference
  (default 4096, as in training). `bridgeseg.predict()` already accepted `num_points`; the flag
  now exposes it on the command line. Every point of the sampler pool is still covered
  `--votes` times, and the class probabilities are averaged as before.

### Notes from use on other data (December 2026)
Found while using BridgeSeg as the segmentation front end of a bridge-parsing study
(45 scans of 34 structures, five classes). The model there was a `global`-mode model
retrained on 29 training scans; settings were compared on 8 validation scans only:

| points per sample at inference | val mIoU | val pier IoU | test mIoU (8 scans) |
|---:|---:|---:|---:|
| 4,096 | 0.636 | 0.375 | 0.582 |
| 8,192 | 0.659 | 0.397 | 0.593 |
| 16,384 | 0.665 | 0.412 | 0.579 |

- Denser samples helped on validation, mainly for thin piers, with no change on the test
  scans. Choose `--num_points` on your own validation bridges; 4096 stays the default.
- Memory grows with `num_points`; use `--batch_size 4` for 16384 on a 24 GB GPU.
- Small-batch fine-tuning: with batches of 1–4 samples, the BatchNorm running statistics drift
  and a model can look poor in plain `eval()` mode. `predict()` already uses batch statistics
  (`_bn_batch_statistics`), so it is not affected. Code that evaluates in `eval()` mode
  should re-estimate the running statistics first: call `reset_running_stats()`, set
  `momentum = None`, then run a few hundred training samples forward in `train()` mode
  under `torch.no_grad()`.
