# Dual-object recognition with a vertically integrated 7 × 7 Si-NM tactile sensor array


**Vertically Integrated Silicon Nanomembrane Tactile Sensor Arrays Enabled by Laser-Induced Graphene Vias**
Se Gi Lee†, Soobeen Ji†, Jaejun Lim†, Bogeun Kim, Janghoon Joo, Hee Kyu Lee, Sang Uk Park, Byeong Woon Lee, Wooseok Kim, Doyoung Kim, Sung-Jin Park, Ki Jun Yu\*, Jong Uk Kim\*, Jae-Young Yoo\*, Sang Min Won\*
(† equal contribution, \* corresponding authors; Sungkyunkwan University and Yonsei University)


---

Single-object recordings of the row-scanned 7 × 7 strain-sensor array (three objects × four quadrants × ten press–hold–release trials) are combined by weighted linear superposition into dual-object samples. A frame-wise 2D CNN → BiLSTM-with-attention network with four quadrant heads is trained and evaluated by five-fold cross-validation at the level of the recorded trials. Every number quoted in the manuscript is produced by `obj_recognition_code.ipynb`, and the outputs of the reported run are included in `results/`.

---


- Journal reference and article DOI: xxx
- Archived snapshot of this repository: Zenodo, https://doi.org/10.5281/zenodo.23430207


## Repository Contents

| Path | Content |
|---|---|
| `obj_recognition_code.ipynb` | complete pipeline: loading, resampling, trial-level split, dual-object synthesis, preprocessing, training, evaluation, figure source data. The cell outputs shown are those of the reported run. |
| `data/trials/` | 840 CSV files = 120 single-object trials × 7 addressed rows (format in the next section) |
| `results/` | outputs of the reported run (89 files, described in `results/README.md`): `paper_numbers.json`, `test_predictions_pooled.csv`, `trials.csv`, `environment.json`, figure source data in `figure4b/`, `figure4d/`, `figure4e/`, `supplementary_figure8/`, `supplementary_figure9/`, trained weights in `model_weights/`, synthesis recipes in `synthesis_recipes/` |
| `requirements.txt`, `requirements-lock.txt` | dependencies: minimum versions / exact versions of the reported run |
| `CITATION.cff`, `.zenodo.json` | citation metadata |

## Data format

`data/trials/` holds 120 trials = 3 objects (battery, brush, nail) × 4 quadrants (TR, TL, BR, BL) × 10 press–hold–release trials. Each trial is stored as seven CSV files, one per addressed row of the 7 × 7 array:

```
<object>_<zone>_trial<k>_row<row>.csv      e.g. battery_TR_trial3_row5.csv
object  battery | brush | nail
zone    TR = top-right, TL = top-left, BR = bottom-right, BL = bottom-left (quadrant on which the object was pressed)
k       1–10 (trial number)
row     1–7 (addressed row of the array)
```

```
sample,ch1,ch2,ch3,ch4,ch5,ch6,ch7
0,1401,1392,1351,1304,1329,1279,1245
1,1398,1392,1358,1297,1325,1282,1246
...
```

`sample` is the frame index within the trial (not used by the code); `ch1`–`ch7` are the seven column channels of the addressed row in ADC counts as streamed by the BLE acquisition system. The seven row files of a trial have the same number of frames. The array was read out at 40 ms per row, so one 7 × 7 frame is completed every 280 ms (3.57 frames per second). Trials are 847–883 frames long (about 4 min); the notebook resamples every trial to 860 frames by linear interpolation along the frame axis before any further processing. Each recording starts before contact and comprises the ready, pressing and released phases. One object was mounted on the crosshead of a motorized test stand and pressed onto its designated quadrant; readout used the diode-multiplexed row addressing described in the Experimental Section of the manuscript.

## Running the code

**Google Colab (as in the reported run).** Copy the files of `data/trials/` into `MyDrive/obj_recognition_data/`, open `obj_recognition_code.ipynb` in Colab, select a GPU runtime (T4) and run all cells. Results are written to `MyDrive/obj_recognition_results/`.

**Local machine.** Install the dependencies (`pip install -r requirements.txt`, or `requirements-lock.txt` for the exact versions), start Jupyter in the repository folder and run the cells in order. The notebook reads `data/trials/` and writes to `results_rerun/`.

One run (5 folds × 150 epochs) takes about 7 min on an NVIDIA Tesla T4.

## Reproducing the results

**Without retraining.** `results/test_predictions_pooled.csv` holds the true and predicted class of every quadrant head for all 1,080 pooled test samples; every accuracy, recall and confusion count of the manuscript can be recomputed from it (a snippet is given in `results/README.md`). `results/synthesis_recipes/synthesis_recipe_fold<k>.csv` lists the source trials and weights of every synthetic sample, and `results/model_weights/model_fold<k>.pt` holds the trained weights of each fold.

**With retraining.** All random choices are seeded and cuDNN/cuBLAS run in deterministic mode. On the same GPU model and library versions as the reported run (Tesla T4, Python 3.13, PyTorch 2.11.0+cu130, CUDA 13.0; `results/environment.json`, `requirements-lock.txt`) repeated runs give identical predictions and weights. Other hardware or library versions can change individual predictions slightly.

## Citation

Please cite the manuscript and this repository (`CITATION.cff`; Zenodo DOI above).

## License

Code (`obj_recognition_code.ipynb`): MIT License, see `LICENSE`.
Data and results (`data/`, `results/`): Creative Commons Attribution 4.0 International (CC BY 4.0), see `data/LICENSE.txt`.
