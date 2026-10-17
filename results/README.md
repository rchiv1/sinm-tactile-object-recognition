# Results of the reported run (`results/`, 89 files)

Produced by `obj_recognition_code.ipynb` on Google Colab (NVIDIA Tesla T4, Python 3.13.15, PyTorch 2.11.0+cu130, CUDA 13.0, cuDNN 9.27; see `environment.json`). Repeated runs on this hardware and software give byte-identical predictions and weights. Every CSV in the figure folders starts with `#` metadata lines (sample provenance, time point, normalisation bounds) that Origin and `pandas.read_csv(..., comment="#")` skip.

```
results/
├─ environment.json              library, CUDA/cuDNN and GPU versions of the run
├─ paper_numbers.json            every number quoted in the manuscript
├─ trials.csv                    object, quadrant, trial number and native length (frames) of the 120 recordings
├─ test_predictions_pooled.csv   one row per pooled test sample (1,080): fold, true/predicted configuration,
│                                true/predicted class of each quadrant head  -> basis of all accuracies, Figure 4e and Figure S8
├─ figure4b/                     (27) representative dual-object sample (BatteryTR+BrushTL, fold 1 training split) at frames 0, 100, ..., 800
│   ├─ superposed_raw_t000.csv ... t800.csv                      wA*A + wB*B in ADC counts (top row)
│   ├─ baseline_removed_lowpass_filtered_t000.csv ... t800.csv    after baseline removal and low-pass filtering (middle row)
│   └─ normalized_t000.csv ... t800.csv                          after normalisation, model input (bottom row)
├─ figure4d/                     (2)
│   ├─ accuracy_curve_mean.csv   epoch, exact-match accuracy of training/validation, mean and s.d. over the five folds
│   └─ loss_curve_mean.csv       epoch, loss of training/validation, mean and s.d. over the five folds
├─ figure4e/                     (8)
│   ├─ cm_top-left_ratio.csv, cm_top-right_ratio.csv, cm_bottom-left_ratio.csv, cm_bottom-right_ratio.csv   row-normalised (diagonal = recall)
│   └─ cm_<position>_counts.csv  the same matrices as sample counts
├─ supplementary_figure8/        (2)
│   ├─ cm_configuration_counts.csv   36 true x (36 predicted + Others) configurations, sample counts
│   └─ cm_configuration_ratio.csv    row-normalised
├─ supplementary_figure9/        (36)
│   └─ BatteryTR+BrushTL.csv ...     time-averaged normalised model input of one sample per configuration (fold 1 training split, first sample)
├─ model_weights/                (5)
│   └─ model_fold1.pt ... model_fold5.pt   PyTorch state dict of the epoch with the lowest validation loss of each fold (65,473 parameters)
└─ synthesis_recipes/            (5)
    └─ synthesis_recipe_fold1.csv ... fold5.csv   source trials and weights wA, wB of every synthetic sample of each fold
```

Each 7 × 7 map (`figure4b/`, `supplementary_figure9/`) is stored with rows `row1`–`row7` (addressed rows) and columns `ch1`–`ch7` (column channels), matching the raw data files `<object>_<zone>_trial<k>_row<row>.csv` with channel columns `ch1`–`ch7`. Configuration labels follow the figure panels (`BatteryTR+BrushTL` = battery on the top-right quadrant and brush on the top-left quadrant); `test_predictions_pooled.csv` and the synthesis recipes use the code-internal form `battery@top-right+brush@top-left`.

Figure 4b and Figure S9 show examples from the training split of fold 1 (the first of the five folds); the source trials and weights of every example are recorded in the `#` lines of each file.

## Recomputing the reported numbers without a GPU

```python
import pandas as pd
t = pd.read_csv("results/test_predictions_pooled.csv")
zones = ["top-right", "top-left", "bot-right", "bot-left"]
true = t[[f"true_{z}" for z in zones]].values
pred = t[[f"pred_{z}" for z in zones]].values
print("exact-match %:", 100 * (true == pred).all(axis=1).mean())          # 95.56
print("per fold:", t.assign(ok=(true == pred).all(axis=1)).groupby("fold").ok.mean().mul(100).round(1).tolist())
print("per-position %:", [round(float(100 * (true[:, i] == pred[:, i]).mean()), 1) for i in range(4)])
print("quadrant errors:", int((true != pred).sum()))                        # 77
```

## Regenerating the synthetic data of a fold

`synthesis_recipes/synthesis_recipe_fold<k>.csv` lists, for each sample, the two source trials (`trial_A`, `trial_B`, e.g. `battery_TR_trial03`, which is `data/trials/battery_TR_trial3_row1..7.csv`) and the weights `wA`, `wB`. Load the seven row files of each trial, resample each trial to 860 frames as in cell 2 of the notebook, and form `wA * A + wB * B`; the preprocessing of cell 3 (baseline removal, zero-phase low-pass filtering, percentile normalisation with the training-split bounds) then yields the model input.

## Loading the trained weights

```python
import torch
state = torch.load("results/model_weights/model_fold1.pt", map_location="cpu")
model = DualObjectNet()          # class defined in cell 4 of the notebook
model.load_state_dict(state)
```
