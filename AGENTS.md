# Usage notes

A short checklist for running BridgeSeg on new data, whether by hand or from a script or tool.
It lists the settings that change the result and the mistakes that make scores look wrong.
Details are in `README.md` (section numbers below).

## 1. Minimal run

```bash
pip install -r requirements.txt          # install PyTorch for the machine's CUDA first
python scripts/predict.py --checkpoint checkpoints/bridgeseg_ds2_window.pth --input <file_or_dir> --output results/
```

- Input: **one bridge per file, coordinates in metres** (`.las/.laz/.h5/.npy/.npz/.txt/.csv/.xyz/.pts`).
  Do not normalise or align the cloud yourself; the code finds the bridge axis and normalises each sample.
- Output: `<name>_pred.las` (class in `classification`, `confidence` extra field). If the input has
  labels, `<name>_metrics.json` is written as well.
- Classes: 0 background, 1 pier/abutment, 2 girder, 3 deck, 4 superstructure (railings etc.) (README §1).
  Remap your labels to these five before evaluating.

## 2. Mode decides what one sample covers (README §5.1)

The mode is stored in the checkpoint and used automatically. Check it after loading:
`model.bridgeseg_config["mode"]`.

| mode | one network sample | whole-bridge analysis |
|---|---|---|
| `window` (released checkpoint) | a 10 m slice across the bridge axis, full width and height | the bridge is covered by overlapping windows; every point gets predictions. No change needed for long bridges. |
| `global` | the whole bridge, scaled into the unit sphere | each sample is the whole bridge, so long bridges are sampled sparsely and thin members (piers, railings) suffer. Consider a larger `--num_points` (section 3) or a window-mode model. |

Train and predict with the same mode, window length and sampler. Never override `--sampler` or
the mode of a trained checkpoint unless you retrain.

## 3. `--num_points` (points per network sample)

- Default **4096 = the training size**. Keep it for the released window-mode checkpoint.
- For **global-mode** models on long bridges, a denser sample can help. In one study (global-mode
  model, 29 training scans) validation mIoU was 0.636 / 0.659 / 0.665 at 4096 / 8192 / 16384, mainly
  through better pier IoU, but the test scans did not improve (CHANGELOG). So: **choose
  `--num_points` on a few labelled bridges of your own**, do not assume larger is better.
- Memory grows with `num_points`: use `--batch_size 4` for 16384 on a 24 GB GPU.
- Coverage is independent of `num_points`: every point in the sampler pool is predicted `--votes`
  times (default 3) and the probabilities are averaged.

## 4. Things that make scores look wrong

1. **Labels not remapped** to the five classes, or a different class order. Check `CLASS_NAMES`.
2. **Several bridges in one file**, or a scan in millimetres or feet. One bridge per file, metres.
3. **Evaluating a fine-tuned model in plain `eval()` mode after small-batch training** (batches of
   1-4): BatchNorm running statistics drift. `predict()` already uses batch statistics and is not
   affected; your own evaluation code should re-estimate the running statistics first with
   `bridgeseg.recalibrate_bn(model, batches)`, using batches from the **training sampler** (README §7.1).
4. **Comparing against the paper with a different protocol.** The paper's numbers use the
   label-stratified loader (`--sampler stratified`, `global` mode), which needs ground-truth labels
   and is for reproduction only (README §5.2, §8). Label-free inference gives different numbers.
5. **Intensity-only scans**: pass `--no_color` so that RGB is fed as ones.

## 5. Adapting to new data (README §7)

- Fine-tune or train with `scripts/train.py`; keep the class definitions.
- Tune `--window` to your span lengths and choose `--num_points` / `--votes` on validation bridges.
- Global mode: `--sampler uniform --infer_sampler uniform --bn_eval running --bn_recal 200` (README §7.1).
- Report which mode, window, sampler, `num_points` and `votes` were used; results depend on them.

## 6. Speed

About 6-7 min for a 33 M-point, 80 m bridge on an RTX 4090 with defaults; `--votes 1` is about 3x faster.
