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

## Results

10-fold site-grouped cross-validation, 189 stations from 75 sites. Target: log10(CH4 + 100), CH4 in µg C m⁻² h⁻¹. Spread = standard deviation of the RMSE across the 10 rounds. "Env" = 16 environmental variables, "shares" = methanogen and methanotroph shares, "genera" = 210 genera (CLR).

| Model | Predictors | R² | RMSE | Spread |
|---|---|---|---|---|
| Reference | none (mean of the training sites) | −0.04 | 0.680 | 0.178 |
| Model 1 | soil moisture, linear regression | 0.14 | 0.618 | 0.152 |
| Model 1b | water table, linear regression | 0.23 | 0.585 | 0.139 |
| Model 2 | env, random forest | 0.33 | 0.549 | 0.106 |
| Model 3 | env + shares, random forest | 0.39 | 0.521 | 0.118 |
| Model 4 | env + genera, random forest | 0.47 | 0.487 | 0.114 |
| ET 2 / 3 / 4 | Extra Trees, same three predictor sets | 0.33 / 0.38 / 0.45 | 0.546 / 0.525 / 0.495 | 0.108 / 0.110 / 0.114 |
| XGB 2 / 3 / 4 | XGBoost, same three predictor sets | 0.29 / 0.37 / 0.46 | 0.565 / 0.532 / 0.491 | 0.095 / 0.106 / 0.101 |
| Ridge on genera | stage 1 of the stack alone | 0.45 | 0.496 | 0.102 |
| Stack A | env + microbial score (ridge on genera, then forest) | 0.43 | 0.503 | 0.097 |
| Stack B | env + shares + microbial score | 0.44 | 0.501 | 0.101 |

The nine other models with nested tuning (Ridge, Elastic Net, SVR, KNN, gradient boosting, MLP, PLS, kernel ridge, Gaussian process) are in Part 4 of the notebook. Elastic Net on env + genera is the best of them (R² 0.55, RMSE 0.449).

- All models clearly beat the reference.
- For the random forest, Extra Trees and XGBoost, microbes lower the error in most rounds, but the gain is smaller than its spread. The stack with one microbial score lowers the error in all 10 rounds (Stack A: gain 0.044, spread 0.025).
- The model underestimates the strongest emitters. It is suitable for screening sites and deciding where to measure, not for emission numbers.
- The robustness checks (Q5) and the SHAP analysis (Q4) are in Part 6 of the notebook.

## Repository contents

| File | Content |
|---|---|
| `README.md` | This file. |
| `PEATLAND-GHG_full_project.ipynb` | The complete analysis in one notebook, in seven parts: (1) course setup and first look at the data, (2) data exploration and first models, (3) random forests with extra checks, (4) base models with nested tuning, (5) homework 10, (6) robustness checks and SHAP, (7) Extra Trees, XGBoost, stacking and the project graphs. |
| `homework/` | Course homework notebooks: `IDS2026_HW07.ipynb` and `IDS2026_HW10.ipynb`. |
| `requirements.txt` | Python packages needed to run the analysis. |
| `.gitignore` | Keeps checkpoints, system files and the data out of the repository. |
| Data (three CSV files) | **Not included** (see *Data* below). Place them next to the notebook. |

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
- `numpy`, `pandas`, `matplotlib`, `seaborn`, `xgboost`, `shap`, `jupyter`
- `scikit-learn` **1.6 or newer**, because `GroupKFold(shuffle=True)` was added in 1.6

```bash
git clone https://github.com/SofiiaPop/peatland-ghg.git
cd peatland-ghg
pip install -r requirements.txt
```

### 2. Data

Put the three CSV files in the same folder as the notebook. A local run reads them from there. In Google Colab, some parts mount Google Drive and read from `MyDrive/IDS-GroupProject/`, while others read from the current working directory, so the files are needed in both places. The paths are set separately in different parts of the notebook.

### 3. Run

Open the notebook and choose **Kernel → Restart & Run All**. All random steps use the seed `SEED = 42`, so repeated runs use the same random splits.

```bash
jupyter notebook PEATLAND-GHG_full_project.ipynb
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
5. **Check robustness.** The checks are: leaf size 1, 3 and 10; five other random site splits; a bootstrap over sites; leave-regions-out validation; target constant +1000; putting the low-depth stations back; and removing the stations with moisture > 1. SHAP values are computed for Models 3 and 4.

## References

- Pärn et al. (2025): CH4 fluxes and soil conditions of the global peatland survey. This is the source of the station table and of the soil-moisture baseline.
- Bahram et al. (2022): soil metagenomes of the same survey. The published site names come from its Supplementary Data 1.
- Pärn et al. (2018): the log(flux + constant) transformation used for gas fluxes from this survey.
- Course guideline: *Pipelines: Predicting Peatland CH4 Emissions from Soil Conditions and Microbes*.
