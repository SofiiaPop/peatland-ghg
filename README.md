# peatland-ghg

**Predicting peatland methane (CH4) emissions from soil conditions and soil microbes**

Group project G3, *AI-Driven Modelling of Microbiome-Driven Greenhouse Gas Fluxes in Peatlands*, LTAT.02.002 Introduction to Data Science, University of Tartu, autumn 2026.

**Authors:** Sofiia Popeniuk, Anna Khabevych, Yasin Sutoglu

---

## Motivation

Methane is a strong greenhouse gas, and wet peatlands are the largest natural source of it. How much CH4 leaves the peat depends on two groups of microbes:

- **methanogens** (archaea) produce CH4 in water-saturated peat where there is no oxygen,
- **methanotrophs** (mostly bacteria) consume part of it where oxygen reaches the peat, mostly in the upper, drier layer.

The flux measured at the surface is the balance of the two, and the water table and soil moisture control that balance. A global survey measured CH4 fluxes, soil conditions and soil metagenomes at 75 peatland sites on six continents. Pärn et al. (2025) showed that soil moisture and the water table explain a good part of the differences between sites. Measuring CH4 directly takes repeated chamber campaigns, so a model that predicts it from a one-off site visit would help to decide where to measure.

## Goal

**Main question:** does adding microbial data improve the prediction of CH4 emissions at *unseen* peatland sites beyond what soil conditions already predict?

| | Question |
|---|---|
| Q1 | How well does a simple model using only soil moisture predict CH4 at unseen sites? |
| Q2 | How well does a random forest using 16 environmental variables do? |
| Q3 | Do microbial predictors (methanogen and methanotroph shares, or all genera) improve the prediction beyond the environmental variables? |
| Q4 | Which predictors does the model rely on most, and are methanogens or methanotrophs among them? |
| Q5 | Does the answer to Q3 stay the same when reasonable analysis choices change? |

All scores are measured on sites that the model never saw during training (site-grouped cross-validation).

## Results so far

10-fold site-grouped cross-validation, 189 stations from 75 sites. Target: log10(CH4 + 100), CH4 in µg C m⁻² h⁻¹. Spread = standard deviation of the RMSE across the 10 rounds.

| Model | Predictors | R² | RMSE | Spread |
|---|---|---|---|---|
| Reference | none (mean of the training sites) | −0.04 | 0.680 | 0.18 |
| Model 1 | soil moisture, linear regression | 0.14 | 0.618 | 0.15 |
| Model 1b | water table, linear regression | 0.23 | 0.585 | 0.14 |
| Model 2 | 16 environmental variables, random forest | 0.33 | 0.549 | 0.11 |
| Model 3 | + methanogen and methanotroph shares | 0.39 | 0.521 | 0.12 |
| Model 4 | + 210 genera (CLR) | 0.47 | 0.487 | 0.11 |

- All models clearly beat the reference.
- Microbes lower the error in 7 of 10 rounds, but the gain (0.03 for Model 3, 0.06 for Model 4) is smaller than its spread. A bootstrap over sites gives 95 % intervals that just include zero. **Our answer to Q3 so far: a small gain, probably positive, not proven.**
- When whole regions are left out, all scores get worse. The forest on environmental variables alone is then no better than the water-table line.
- The model underestimates the strongest emitters. It is suitable for screening sites and deciding where to measure, not for emission numbers.

The SHAP analysis (Q4) and the remaining robustness checks (Q5) are in progress.

## Repository contents

| File | Content |
|---|---|
| `README.md` | This file. |
| `IDS2026_HW10_with_task3.ipynb` | Main analysis notebook: data preparation, site-grouped cross-validation, baselines, random forests (Models 2–4), evaluation and robustness checks. It runs on its own from the three CSV files. |
| `data/` | **Not included** (see *Data* below). Place the three CSV files here or next to the notebook. |

### Data (not in this repository)

The data are for course use only and may not be shared or published without the data owners' agreement, so they are not committed. The analysis needs these three files, provided by the course:

| File | Content |
|---|---|
| `MIEF-PEAT_CH4_dataset_v0.csv` | The data table: 196 stations × 241 columns. Identity (station, site, coordinates, land use), CH4 flux and target, 16 environmental variables, methanogen and methanotroph shares, 210 genus read counts (Kaiju), and quality flags. |
| `CH4_data_dictionary_v0.csv` | Meaning, unit and source of every column, plus the abbreviations used in column names. |
| `CH4_genus_info_v0.csv` | One row per genus column: taxonomy, methane group (methanogen / methanotroph), mean relative abundance, prevalence, and abundance in the negative control. |

## How to repeat the analysis

### 1. Requirements

- Python 3.11 or newer (we used 3.13)
- `numpy`, `pandas`, `matplotlib`, `jupyter`
- `scikit-learn` **1.6 or newer**, because `GroupKFold(shuffle=True)` was added in 1.6

```bash
git clone https://github.com/SofiiaPop/peatland-ghg.git
cd peatland-ghg
pip install numpy pandas matplotlib jupyter "scikit-learn>=1.6"
```

### 2. Data

Put the three CSV files in the same folder as the notebook. The notebook reads them from `./`. In Google Colab it mounts Google Drive and reads them from `MyDrive/IDS-GroupProject/`. Change `DATA_DIR` in the first code cell if your files are somewhere else.

### 3. Run

Open the notebook and choose **Kernel → Restart & Run All**. All random steps use the seed `SEED = 42`, so the numbers above are reproduced exactly.

```bash
jupyter notebook IDS2026_HW10_with_task3.ipynb
```

### 4. What the notebook does

1. **Prepare the data**
   - Remove the 2 stations without a CH4 value.
   - Remove the 5 stations with `low_depth_flag` (fewer than 100,000 reads). They are removed for every model, so all models are scored on the same 189 stations.
   - Target: `y = log10(CH4_ugC_m2_h + 100)`. The constant handles negative fluxes (CH4 uptake, down to about −65).
   - Genus read counts become relative abundances (descriptive use) and CLR values, with a pseudocount of 0.5 (model input).
   - The 13 stations with impossible soil moisture (`moisture_above_1`) are kept and flagged.
2. **Split by site.** We use `GroupKFold(n_splits=10, shuffle=True, random_state=42)` with `groups = site`, so all stations of a site are always in the same round. Every model uses the same 10 rounds.
3. **Fit the models.** Models are fitted inside a scikit-learn pipeline. Missing environmental values are filled with the median of the training sites in each round, which prevents leakage. The random forests use 500 trees, `max_features = 1/3` and `min_samples_leaf = 3`.
4. **Score the models.** R² and RMSE are computed over the pooled test predictions, and the RMSE of each round gives the spread. A difference between models only counts if it is larger than its spread across rounds.
5. **Check robustness.** The checks are: leaf size 1, 3 and 10; five other random site splits; a bootstrap over sites; and leave-regions-out validation. Still to do: target constant +1000, putting the low-depth stations back, removing the stations with moisture > 1, and SHAP values for Models 3 and 4.

## References

- Pärn et al. (2025): CH4 fluxes and soil conditions of the global peatland survey. This is the source of the station table and of the soil-moisture baseline.
- Bahram et al. (2022): soil metagenomes of the same survey. The published site names come from its Supplementary Data 1.
- Pärn et al. (2018): the log(flux + constant) transformation used for gas fluxes from this survey.
- Course guideline: *Pipelines: Predicting Peatland CH4 Emissions from Soil Conditions and Microbes*.
