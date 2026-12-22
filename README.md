# clay-lithium-swir

**Can short-wave infrared (SWIR) spectra quantify the mineralogy of clay-type lithium deposits in boreholes the model has never seen, and where does that fail?**

In clay-type lithium deposits the lithium is held in a clay-rich host, and the proportions of kaolinite, illite, diaspore, chlorite and carbonate in that host matter for both ore definition and processing. Quantitative XRD (QXRD) measures them accurately but slowly, while a SWIR spectrum takes seconds and responds directly to Al-OH, Mg-OH and carbonate bonds. This project uses an open dataset of 703 samples with paired SWIR spectra and QXRD to test how well physics-based indices, chemometric models and a 1D convolutional network predict mineral abundances in unseen boreholes and in unseen deposit series. It then checks where the errors come from.

![Borehole profile](figures/fig0_borehole_PDC4306_profile.png)

**Figure 0.** Borehole PDC4306. Left: continuum-removed absorption depth for each powder sample (960 to 2500 nm). Right: QXRD mineralogy of the same samples. The 2205 nm Al-OH feature follows the kaolinite-rich interval and the 2335 nm carbonate feature marks the dolomite (S01, S02) and calcite (S18, S34) samples.

## Results

### Data

703 powder spectra (288 bands, 960 to 2500 nm) pair with seven QXRD mineral abundances. They come from 60 boreholes and profiles in three series: PDC (505 samples, 42 boreholes), ST (175 samples, 16) and ET (23 samples, 2). A further 787 spectra pair with bulk geochemistry (Al, Ca, Mg, K, Fe, Ti).

![Spectral physics](figures/fig1_swir_spectral_physics.png)

**Figure 1.** (A) Mean continuum-removed spectra of samples dominated by one mineral. (B) Diagnostic absorption positions between 2100 and 2440 nm.

### Unseen boreholes (10-fold borehole-grouped cross-validation)

| Model | Mean R², 5 major minerals | Mean MAE, 5 major minerals (wt%) | Mean R², all 7 |
|---|---:|---:|---:|
| Band-depth indices + ridge | 0.684 | 7.16 | 0.573 |
| PLSR, raw reflectance | 0.703 | 7.29 | 0.606 |
| PLSR, SNV + first derivative | 0.760 | 6.43 | 0.690 |
| Ridge, SNV + first derivative | 0.792 | 5.99 | 0.725 |
| Ridge, continuum removed | 0.798 | 5.95 | 0.726 |
| 1D-CNN, SNV + first derivative | **0.860** | **3.80** | **0.798** |

The five major minerals are calcite, dolomite, chlorite, kaolinite and illite. The CNN was trained with fixed settings (110 epochs, cosine learning-rate schedule), with no tuning on the test folds.

| Mineral (1D-CNN) | R² | MAE (wt%) |
|---|---:|---:|
| Kaolinite | 0.937 | 3.2 |
| Calcite | 0.911 | 4.2 |
| Dolomite | 0.876 | 3.5 |
| Illite | 0.871 | 4.9 |
| Diaspore | 0.808 | 1.2 |
| Chlorite | 0.707 | 3.2 |
| Montmorillonite | 0.476 | 1.7 |

![Model benchmark](figures/fig2_swir_model_benchmark.png)

**Figure 2.** (A) Borehole-grouped R² for each mineral and model. (B) CNN predictions against QXRD for the four main minerals, coloured by mean albedo.

The carbonate scores need a closer look, because calcite and dolomite are bimodal in this dataset. 72% of samples have less than 5 wt% calcite and 17% have more than 50 wt%, so a large part of the R² comes from separating carbonate rocks from claystones. On the samples with intermediate contents (5 to 95 wt%), the CNN error rises to 10.1 wt% for calcite (n = 146) and 14.2 wt% for dolomite (n = 73). Kaolinite and illite hold up in that range (MAE 4.5 and 6.1 wt%, R² 0.90 and 0.78).

### Unseen deposit series

Training on PDC only and testing on ST and ET (198 samples) is harder than the borehole split, since the host rock changes between series.

| Mineral | 1D-CNN R² | 1D-CNN MAE (wt%) |
|---|---:|---:|
| Kaolinite | 0.928 | 4.5 |
| Calcite | 0.735 | 4.7 |
| Illite | 0.664 | 8.4 |
| Dolomite | -0.200 | 5.5 |
| Chlorite | -0.539 | 5.1 |

Kaolinite transfers well. Dolomite and chlorite do not, so a model calibrated on one deposit should be checked against local QXRD before it is used on another.

### Bulk chemistry and error sources

Ridge regression on first-derivative spectra predicts bulk Ca (R² 0.85), Al (0.84), K (0.83), Mg (0.83) and Ti (0.79) in unseen boreholes, while Fe is weaker (0.54).

The CNN error per sample decreases with mean albedo (Spearman r = -0.33, p = 3.2e-19) and increases with pyrite content (r = +0.19, p = 7.1e-7), while Fe oxides show no significant effect (p = 0.09). The 76 darkest samples (albedo below 0.20) have a median pyrite content of 11.3 wt%, against 1.5 wt% in the rest, and a mean error of 5.1 wt% against 3.7 wt%. Pyrite has no diagnostic SWIR feature and darkens the spectrum, so dark, sulfide-rich samples are where the method is least reliable.

![Geochemistry and error audit](figures/fig3_geochem_and_quenching_audit.png)

**Figure 3.** (A) Borehole-grouped R² for bulk elements. (B) CNN error per sample against mean albedo, coloured by QXRD pyrite.

## Method

1. **Pairing.** Sample IDs from the spectral, QXRD and geochemistry tables are normalised to a common format and joined. The borehole ID is taken from the sample ID.
2. **Preprocessing.** Standard normal variate (SNV), Savitzky-Golay first derivative (window 11, order 2) and upper convex hull continuum removal.
3. **Models.** Ridge on 14 band-depth indices, PLSR (14 components) on raw and derivative spectra, ridge with internal alpha selection on derivative and continuum-removed spectra, and a multi-output 1D-CNN on two input channels (SNV and first derivative).
4. **Validation.** 10-fold GroupKFold by borehole, and a cross-series transfer test (PDC to ST and ET). Scaling is fitted on each training fold only.

## Reproduce

Python ≥ 3.10. The full run takes about 10 minutes on a laptop CPU, most of it CNN training.

```bash
pip install -r requirements.txt

python scripts/01_pair_samples.py          # pairing and data checks
python scripts/02_spectral_models.py       # all models, borehole CV, transfer test, error audit
python scripts/03_figures.py               # Figures 1 to 3
python scripts/04_borehole_profile.py      # Figure 0 (pass another borehole ID as argument)
```

## Repository structure

```text
clay-lithium-swir/
├── data/                                  # powder spectra, QXRD and geochemistry from the Zenodo record
├── figures/                               # Figures 0 to 3
├── results/
│   ├── spectral_model_results.json        # all CV, transfer and audit metrics
│   ├── swir_qxrd_audited_703.csv          # per-sample CNN predictions and errors
│   └── wavelength_coefficients_ridge_d1.csv
├── scripts/
├── LICENSE
├── README.md
└── requirements.txt
```

## Limitations

- Lithium itself is not predicted. The open geochemistry table reports Al, K, Fe, Ca, Mg, Sr, Mn and Ti but not Li, so the models describe the host mineralogy only.
- All spectra are homogenised powders. Drill-core surfaces and outcrops add grain-size, shadow and moisture effects that need their own validation.
- Carbonate R² values are inflated by the bimodal distribution of calcite and dolomite (see above).
- Sample depths are not available, so borehole profiles are shown in sampling order.

## Built with

Python, PyTorch, scikit-learn, pandas, SciPy and matplotlib. Developed with the Google Antigravity agentic coding environment; every number and figure in this repository is produced by the scripts above from public data.

## License and data attribution

Code: MIT License.

Data: Zhang, Q., Liu, L., and Mei, J. (2026). *Proximal multi-scenario SWIR hyperspectral dataset of clay-type lithium deposits from China with mineral abundances and geochemistry* (v1). Zenodo. [doi:10.5281/zenodo.19142250](https://doi.org/10.5281/zenodo.19142250). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tables in `data/` come from the powder scenario of this record (spectra as 5 x 5 pixel averages), together with its QXRD and geochemistry tables.

Reference: Zhang, Q., Liu, L., and Mei, J. (2026). A multi-scenario proximal hyperspectral dataset of clay-type lithium deposits from China with mineral abundances and geochemistry. *Earth System Science Data Discussions* (preprint, under review). [doi:10.5194/essd-2026-244](https://doi.org/10.5194/essd-2026-244)
