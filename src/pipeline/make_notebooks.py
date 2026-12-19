"""Generate the project notebooks (Markdown discussion + code) and the single Colab notebook.

    python -m src.pipeline.make_notebooks          # write notebooks/*.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb

The notebooks read the outputs of src.pipeline.run_all; set RUN_PIPELINE = True
in the first code cell to rebuild everything from the minute streams instead.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks"

SETUP = r'''# --- Setup: works locally (repo root or notebooks/) and on Google Colab ---------
import os, sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and not Path("mechine-learning-").exists():
    !git clone -q https://github.com/ravinduanushka/mechine-learning-.git
    %cd mechine-learning-
    !git checkout -q feature/end-to-end-pipeline
    !pip -q install -r requirements.txt
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
TABLES, FIGURES, PROCESSED = ROOT / "reports/tables", ROOT / "reports/figures", ROOT / "data/processed"
RUN_PIPELINE = False   # True = recompute this stage (minutes) instead of reading saved outputs
if not (ROOT / "data/interim/day_wear_qc.parquet").exists():   # fresh clone: interim files are git-ignored
    from src.pipeline import data_stage
    data_stage.run()        # downloads the CDC files and rebuilds the cohort (~2 min)
'''


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


# =====================================================================================
NB01 = [
    md("""
# 01 · Cohort, label and wear-time quality control
**Team CYLIX (Group 14) · EC5203 Machine Learning · University of Ruhuna**
*Machine-learning-based prediction of cardio-metabolic risk from wearable physical-activity data (NHANES 2011–2014)*

This notebook builds the analytic cohort (proposal §4.1–4.3). Every exclusion is recorded in an
attrition table. The clinical measurements used to define the label are **quarantined**: they are
written to `data/interim/` and never enter a feature table.

| Step | Code |
|---|---|
| Clinical files (DEMO, BMX, BPX, BPQ, GLU, TRIGLY, HDL, DIQ, SMQ) for cycles G and H | `src/data/cohort.py` |
| Harmonised metabolic-syndrome label | `src/data/labels.py` |
| Minute-level wear detection and per-day features | `src/features/minute_features.py` |
| Orchestration, cross-check with CDC `PAXDAY`, 80/20 split | `src/pipeline/data_stage.py` |
"""),
    code(SETUP),
    code("""
if RUN_PIPELINE:
    from src.pipeline import data_stage
    data_stage.run()
data = pd.read_parquet(PROCESSED / "analysis_dataset.parquet")
config = json.loads((PROCESSED / "pipeline_config.json").read_text())
print(data.shape); config
"""),
    md("""
## 1. Outcome: harmonised metabolic syndrome (Alberti et al., 2009)

The target is 1 when **at least 3 of 5** components are abnormal:

| Component | Abnormal if | Or treated with |
|---|---|---|
| Waist circumference | ≥ 102 cm (men), ≥ 88 cm (women) | – |
| Triglycerides | ≥ 150 mg/dL | lipid-lowering drug (BPQ100D) |
| HDL cholesterol | < 40 mg/dL (men), < 50 mg/dL (women) | lipid-lowering drug (BPQ100D) |
| Blood pressure (mean of readings) | SBP ≥ 130 or DBP ≥ 85 mmHg | antihypertensive (BPQ050A) |
| Fasting glucose | ≥ 100 mg/dL | insulin or oral agents (DIQ050 / DIQ070) |

**Corrections made in this version** (the v1 pipeline used at the progress evaluation had them wrong):
* A component whose measurement is missing is now **unknown**, not "normal". Participants with an
  unknown component are removed, as the proposal states (§4.2). v1 silently counted them as healthy,
  which biased the label towards 0.
* The male waist threshold is `≥ 102` (v1 used `> 102`).
* A diastolic reading of 0 (NHANES code for "not audible") is treated as missing.
* Triglycerides and glucose are valid only in the **morning fasting subsample** (`WTSAF2YR > 0`),
  so the cohort is restricted to it. Pregnant participants are excluded because the thresholds do not apply.
"""),
    code("""
attrition = pd.read_csv(TABLES / "cohort_attrition.csv")
attrition
"""),
    code("""
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.barh(attrition.step[::-1], attrition.n[::-1], color="#4f94e6")
for i, (n, p) in enumerate(zip(attrition.n[::-1], attrition.prevalence[::-1])):
    ax.text(n + 100, i, f"n = {n:,}   (MetS {p:.1%})", va="center", fontsize=9)
ax.set(xlabel="participants", title="Cohort attrition (both cycles)", xlim=(0, attrition.n.max() * 1.35))
plt.tight_layout(); plt.show()
"""),
    md("""
## 2. Wear-time rule (proposal eq. 2)

A day is **valid** if it has at least 600 minutes (10 h) of *wake wear*. Wake wear means the CDC
sleep/wake/non-wear prediction `PAXPREDM = 1` and no quality-control flag (`PAXFLGSM` empty).
Only days 2–8 are used because days 1 and 9 are partial recording days. A participant needs at least
**3 valid days**.

**The most important fix in this project:** v1 read wear time from `PAXAISMD`. That column counts
*80 Hz samples in idle-sleep mode*; it is not a number of minutes. The correct column is `PAXWWMD`
("valid wake-wear minutes"). We now compute wear directly from the minute data and check it against
`PAXWWMD`: the number of valid days agrees for **every** participant (agreement = 1.0 below).
"""),
    code("""
pd.Series(config["wear_crosscheck"])
"""),
    code("""
qc = pd.read_parquet(ROOT / "data/interim/day_wear_qc.parquet")
cohort_days = qc[qc.SEQN.isin(data.index)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].hist(cohort_days.wake_wear_min, bins=60, color="#4f94e6"); axes[0].axvline(600, color="k", ls="--")
axes[0].set(title="Wake-wear minutes per day (days 2-8)", xlabel="minutes")
data.n_valid_days.value_counts().sort_index().plot.bar(ax=axes[1], color="#0f4c99", rot=0)
axes[1].set(title="Valid days per participant (cohort)", xlabel="valid days")
plt.tight_layout(); plt.show()
"""),
    md("""
## 3. Final cohort and train/test split

The split is stratified on the label and made **once, before any learning step** (80/20, seed 42).
Everything learned from data (imputation medians, scaling, intensity tertiles, PCA, k-means, feature
selection, SMOTE) is fitted later inside each training fold, never on the test set.
"""),
    code("""
summary = data.groupby("split").agg(n=("metabolic_syndrome_target", "size"),
                                    prevalence=("metabolic_syndrome_target", "mean"),
                                    age_mean=("age", "mean"), female=("female", "mean"))
summary
"""),
    code("""
q = pd.read_parquet(ROOT / "data/interim/quarantined_clinical_biomarkers.parquet")
comp = q[["c_waist", "c_trig", "c_hdl", "c_bp", "c_glu"]].mean().rename("share abnormal")
display(comp.to_frame().T.round(3))
q.criteria_sum.value_counts().sort_index().plot.bar(rot=0, color="#4f94e6", figsize=(6, 3),
    title="Number of abnormal components (≥ 3 = metabolic syndrome)"); plt.show()
"""),
    md("""
### Discussion
* The fasting-subsample restriction removes the most participants, about half of the adults. This is a
  design feature of NHANES, not a data problem: only the morning subsample has valid fasting glucose
  and triglycerides.
* The final cohort is smaller than v1's 4,603, but every participant now has a **correct** label and
  **correct** wear time. Prevalence is about 45 %, so the classes are only mildly imbalanced.
* None of the quarantined variables (waist, BP, lipids, glucose, medication) is used as a feature. A
  test in `tests/test_end_to_end_pipeline.py` enforces this.
"""),
]

# =====================================================================================
NB02 = [
    md("""
# 02 · Exploratory data analysis
We compare participants with and without metabolic syndrome (MetS) on demographics and on the
participant-level activity features, using the **training split only**, so that the EDA cannot
influence any decision about the test set.
"""),
    code(SETUP),
    code("""
data = pd.read_parquet(PROCESSED / "analysis_dataset.parquet")
train = data[data.split == "train"]
y = train.metabolic_syndrome_target
print(f"training participants: {len(train):,}   prevalence: {y.mean():.3f}")
"""),
    md("## 1. Demographics"),
    code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
bins = pd.cut(train.age, [20, 30, 40, 50, 60, 70, 81], right=False)
y.groupby(bins, observed=True).mean().plot.bar(ax=axes[0], rot=0, color="#0f4c99", title="MetS prevalence by age")
y.groupby(train.race).mean().sort_values().plot.barh(ax=axes[1], color="#4f94e6", title="by race / ethnicity")
y.groupby(train.education).mean().sort_values().plot.barh(ax=axes[2], color="#4f94e6", title="by education")
for ax in axes: ax.set_xlabel("")
plt.tight_layout(); plt.show()
"""),
    md("## 2. Activity features by class"),
    code("""
from src.features.feature_sets import SETA_NUMERIC, SETB_NUMERIC
from sklearn.metrics import roc_auc_score
rows = []
for c in SETA_NUMERIC + SETB_NUMERIC:
    m = train[c].notna()
    rows.append({"feature": c, "median (no MetS)": train.loc[y == 0, c].median(),
                 "median (MetS)": train.loc[y == 1, c].median(),
                 "univariate AUC": roc_auc_score(y[m], train.loc[m, c]),
                 "Spearman r with age": train[c].corr(train.age, method="spearman")})
uni = pd.DataFrame(rows).assign(strength=lambda d: (d["univariate AUC"] - 0.5).abs()).sort_values("strength", ascending=False)
uni.drop(columns="strength").round(3)
"""),
    code("""
top = uni.feature.head(8).tolist()
fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
for ax, c in zip(axes.ravel(), top):
    lo, hi = train[c].quantile([0.01, 0.99])
    for k, col in [(0, "#4f94e6"), (1, "#f47230")]:
        ax.hist(train.loc[y == k, c].clip(lo, hi), bins=40, alpha=0.55, density=True, color=col,
                label=["no MetS", "MetS"][k])
    ax.set_title(c, fontsize=10)
axes[0, 0].legend(); plt.tight_layout(); plt.show()
"""),
    md("## 3. Average 24-hour activity profile"),
    code("""
from src.features.minute_features import PROFILE_COLS
prof = train.groupby(y)[PROFILE_COLS].mean().T
prof.index = range(24)
ax = prof.plot(figsize=(8, 3.6), color=["#4f94e6", "#f47230"], marker="o", ms=3)
ax.set(xlabel="hour of day", ylabel="log10(mean MIMS + 1)", title="Mean hourly activity by class")
ax.legend(["no MetS", "MetS"]); plt.show()
"""),
    code("""
corr = train[SETA_NUMERIC + SETB_NUMERIC].corr(method="spearman")
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=7); ax.grid(False)
fig.colorbar(im, fraction=0.04); ax.set_title("Spearman correlation of activity features"); plt.show()
"""),
    md("""
### Discussion
* **Age** is the strongest single predictor: prevalence rises steeply from the 20s to the 60s. This is why
  Set 0 (demographics only) is already a strong baseline, and why any activity feature must add
  information **beyond** age to be useful.
* Participants with MetS are **less active and less intense**. Total MIMS, the 90th percentile and the
  peak 1-minute and 30-minute intensities are all lower (univariate AUC about 0.30–0.35, which equals
  0.65–0.70 with the sign reversed). They also spend a larger share of wake time sedentary and break
  sedentary time less often.
* Several intensity features are strongly correlated with age (peak 1-min MIMS: r ≈ −0.5). Part of their
  univariate signal is therefore age, which is why we judge them by the *gain over Set 0* in the models.
* The two classes differ mainly in daytime **amplitude** (the height of the 24-h profile), not in timing.
* Many features are highly inter-correlated (e.g. total MIMS, mean wake MIMS, percentiles). This motivates
  regularised models, LDA shrinkage and the feature-selection experiment E2.
"""),
]

# =====================================================================================
NB03 = [
    md("""
# 03 · Feature engineering
Features are computed **per valid day** from the minute data (`PAXMTSM` MIMS, `PAXPREDM` wear state,
`PAXFLGSM` QC flags) and then averaged over a participant's valid days (proposal eq. 3–5). v1 averaged
the minutes into one "typical day" first, which mixes valid and invalid days and smooths out bouts.

**Nested feature sets** (Set 0 ⊂ A ⊂ B) let us measure what each layer adds:

| Set | Contents | Count (model inputs) |
|---|---|---|
| **Set 0** demographic | age, sex, race/ethnicity, education, income-to-poverty ratio, smoking (incl. *unknown*), survey cycle, number of valid days | 16 |
| **Set A** + basic activity | + total MIMS/day, wake-wear minutes, sleep-wear minutes | 19 |
| **Set B** + engineered | + intensity distribution, sedentary behaviour, rhythm, intensity tertiles, PCA + k-means phenotypes | 44 |
"""),
    code(SETUP),
    code("""
from src.features import minute_features as mf
from src.features.feature_sets import ENGINEERED_GROUPS, columns_for
data = pd.read_parquet(PROCESSED / "analysis_dataset.parquet")
for g, cols in ENGINEERED_GROUPS.items():
    print(f"{g:28s}", ", ".join(cols))
print("\\nsedentary threshold:", mf.SEDENTARY_MIMS, "MIMS/min | valid day:", mf.MIN_WAKE_MINUTES,
      "wake-wear min | min valid days:", mf.MIN_VALID_DAYS)
"""),
    md("""
## 1. Per-day features (one participant as an example)

| Feature | Definition (on wake-wear minutes of a valid day) |
|---|---|
| `total_mims` | sum of MIMS over all valid wear minutes |
| `mean_wake_mims`, `mims_p50`, `mims_p90` | mean, median and 90th percentile of MIMS |
| `peak_1min_mims`, `peak_30min_mims` | highest 1-minute value and highest 30-minute rolling mean |
| `intensity_gradient` | slope of log(minutes) on log(intensity bin): more negative = less time at high intensity |
| `sedentary_fraction` | share of wake minutes with MIMS < 10 |
| `sedentary_bouts_30min`, `mean_sedentary_bout_min` | number of ≥ 30-min sedentary runs, mean sedentary run length |
| `sedentary_breaks_per_hour` | transitions from sedentary to active per wake hour |
| `active_bouts_10min` | runs of ≥ 10 active minutes |
| `relative_amplitude` | (M10 − L5)/(M10 + L5): most active 10 h vs least active 5 h |

Participant-level rhythm features use all valid days: `interdaily_stability`, `intradaily_variability`,
`day_to_day_cv_mims`, `weekend_minus_weekday_mims`, and the peak activity hour encoded as sin/cos.

**Sedentary threshold.** There is no published MIMS cut-point. We use 10 MIMS/min as an approximation
from the MIMS–ActiGraph equating literature, and label it an assumption. Experiment E6 shows how much the
sedentary group contributes, and the intensity tertiles below avoid fixed cut-points altogether.
"""),
    code("""
qc = pd.read_parquet(ROOT / "data/interim/day_wear_qc.parquet")
example = data.index[0]
qc[qc.SEQN == example].round(2)
"""),
    md("""
## 2. Features fitted inside the model pipeline

Two feature groups depend on the distribution of the data. If they were computed on the full dataset,
the test set would leak into training. They are therefore scikit-learn transformers
(`src/features/transformers.py`) placed **inside** the pipeline and refitted in every CV fold:

* **Intensity tertiles** (`IntensityTertiles`). Each participant has a fine histogram (191 bins) of
  wake-minute MIMS. On the training fold, the pooled distribution is split into thirds, and each person
  gets minutes/day in the **low / moderate / high** band. This is data-driven and needs no MIMS
  cut-points (proposal features 18–20).
* **Activity phenotypes** (`ActivityPhenotypes`). PCA (3 components) and k-means on the 24-hour
  log-MIMS profile. The number of clusters was chosen **once** by silhouette on the training split only.
"""),
    code("""
scan = pd.read_csv(TABLES / "kmeans_silhouette_scan.csv"); display(scan.round(3))
from src.features.transformers import ActivityPhenotypes, IntensityTertiles
train = data[data.split == "train"]
pheno = ActivityPhenotypes(n_clusters=int(scan.loc[scan.silhouette.idxmax(), "k"])).fit(train[mf.PROFILE_COLS])
print("PCA explained variance:", pheno.pca_.explained_variance_ratio_.round(3))
tert = IntensityTertiles().fit(train[mf.HIST_COLS])
edges = mf.HIST_EDGES
print("training tertile cut-points (MIMS/min):", [round(edges[i + 1], 2) for i in tert.cut_bins_])
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for i, comp in enumerate(pheno.pca_.components_):
    axes[0].plot(range(24), comp, marker="o", ms=3, label=f"PC{i+1}")
axes[0].axhline(0, color="grey", lw=1); axes[0].set(title="PCA loadings of the 24-h profile", xlabel="hour"); axes[0].legend()
lab = pheno.rank_[pheno.kmeans_.predict(train[mf.PROFILE_COLS])]
for k in sorted(set(lab)):
    m = lab == k
    axes[1].plot(range(24), train.loc[m, mf.PROFILE_COLS].mean().values, marker="o", ms=3,
                 label=f"phenotype {k}: n={m.sum()}, MetS {train.metabolic_syndrome_target[m].mean():.0%}")
axes[1].set(title="k-means activity phenotypes", xlabel="hour", ylabel="log10(MIMS+1)"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
    md("""
### Discussion
* The three components explain 32 %, 23 % and 17 % of profile variance. PC1 contrasts **late-evening /
  night activity with early-morning activity** (a sleep-timing or chronotype axis). PC2 loads positively on
  every hour, most strongly 04:00–07:00, so it reflects **overall level with an early-rising emphasis**. PC3
  contrasts the early-morning hours with the rest of the day.
* The silhouette is highest at k = 2, giving a **low-activity** and a **high-activity** phenotype. MetS prevalence is
  higher in the low-activity phenotype (about 47 % vs 40 % in the training split). Silhouette values are modest (~0.2), so the phenotypes
  are a coarse summary of a continuum rather than sharply separated groups; we report that honestly.
* Tertile cut-points are learned from training data only. Because the transformer is refitted per fold,
  they vary slightly between folds, which is the correct behaviour for leakage-safe validation.
"""),
]

# =====================================================================================
NB04 = [
    md("""
# 04 · Model training (experiment E1)
Eight classical classifiers from proposal Table 4 are trained on each feature set, plus a majority-class
lower bound. All of them run inside the same leakage-safe pipeline:

`impute (median / most frequent) → scale / one-hot → intensity tertiles + PCA/k-means (Set B) → classifier`

* **Tuning:** grid search with 5-fold stratified CV on the training split, maximising ROC-AUC (proposal eq. 6).
* **Class imbalance:** `class_weight="balanced"` for LR, SVM, DT and RF. Experiment E3 compares the alternatives.
* **Decision threshold:** the threshold that maximises F1 on **out-of-fold** training predictions. The test
  set is not used to choose it.
* **SVM probabilities:** Platt scaling via `CalibratedClassifierCV` (the `probability=True` option is deprecated in scikit-learn 1.9).
"""),
    code(SETUP),
    code("""
if RUN_PIPELINE:
    from src.pipeline import train_stage
    train_stage.run()         # about 15 minutes on 16 cores
from src.models.classifiers import FAMILY, MODEL_NAMES, get_param_grids
pd.DataFrame({"family": FAMILY, "grid": {m: str(g) for m, g in get_param_grids().items()}}).loc[MODEL_NAMES]
"""),
    code("""
cv = pd.read_csv(TABLES / "e1_cv_results.csv")
table = cv.pivot(index="model", columns="feature_set", values="cv_roc_auc_mean").loc[MODEL_NAMES]
table = table[["Set 0", "Set A", "Set B", "Set C", "Set D", "Set E"]]
table["gain A vs 0"] = table["Set A"] - table["Set 0"]; table["gain B vs A"] = table["Set B"] - table["Set A"]
table["gain C vs B"] = table["Set C"] - table["Set B"]; table["gain D vs B"] = table["Set D"] - table["Set B"]
table["gain E vs D"] = table["Set E"] - table["Set D"]
table.round(3)
"""),
    code("""
display(Image(FIGURES / "f00_cv_roc_auc_e1.png", width=850))
cv[cv.feature_set == "Set B"][["model", "cv_roc_auc_mean", "cv_roc_auc_std", "threshold_f1", "best_params"]].round(3)
"""),
    md("""
### Discussion
* **Activity adds information beyond demographics.** For every model except the single decision tree,
  CV ROC-AUC rises from Set 0 to Set A (about +0.015 to +0.02). The engineered features of Set B add a
  further small gain for the linear models (LR 0.760 → 0.765, LDA 0.759 → 0.766).
* **Linear models are as good as or better than the complex ones.** LR, LDA and the SVM (whose best kernel is
  found by the grid) reach about 0.765, while RF and GB reach about 0.753. With ~3,000 training participants
  and a smooth, roughly monotone relationship between activity, age and risk, there is little non-linear
  structure for ensembles to exploit, and the extra variance costs them.
* **Instance-based and simple probabilistic models are weakest.** k-NN suffers in 44 dimensions, and
  Gaussian NB's independence assumption is violated by the highly correlated activity features (see
  notebook 02). Its very low F1 threshold (≈ 0.05) shows that its probabilities are badly calibrated.
* CV standard deviations (~0.015) are about as large as the differences between the top five models, so
  the ranking among them is not decisive. Notebook 06 tests it formally on the test set.
"""),
]

# =====================================================================================
NB05 = [
    md("""
# 05 · Experiments E2–E6
All experiments use Set B and the hyperparameters tuned in E1. Every data-dependent step, including
feature selection and SMOTE, is refitted inside each CV fold.

| ID | Question | Design |
|---|---|---|
| E2 | Does feature selection help, and which features are chosen stably? | filter (correlation + mutual information), wrapper (RFE with LR and RF), embedded (L1); top-3 models |
| E3 | How should class imbalance be handled? | none vs class weights vs SMOTE; all 8 models |
| E4 | Does survey weighting change performance? | train with / without `WTSAF2YR`, evaluate both ways |
| E5 | Does the model transfer between NHANES cycles? | train on 2011–12, test on 2013–14, and the reverse (re-tuned) |
| E6 | Which feature groups matter? | drop one group at a time from Set B (replaces the step-algorithm comparison in the proposal, because NHANES 2011–14 provides no step counts) |
"""),
    code(SETUP),
    code("""
if RUN_PIPELINE:
    from src.pipeline import experiments
    experiments.run()         # about 8 minutes
"""),
    md("## E2 · Feature selection"),
    code("""
e2 = pd.read_csv(TABLES / "e2_feature_selection.csv")
display(e2.pivot(index="selection", columns="model", values="cv_roc_auc").round(4))
display(e2.groupby("selection")[["n_features", "jaccard_stability"]].mean().round(3))
display(Image(FIGURES / "f07_e2_feature_selection.png", width=1000))
"""),
    md("""
**Discussion E2.** Reducing 44 inputs to 15 costs almost nothing. **RFE with logistic regression is even
slightly better** (+0.004), while the filter and L1 methods lose about 0.005. Every method keeps **age** and
**peak 1-minute MIMS** in every fold, and most also keep mean sedentary bout length, peak 30-minute MIMS,
income and PCA score 3. Wrapper sets are the most stable (Jaccard ≈ 0.73) and filter sets the least (≈ 0.60).
For the final models we keep all features, because the gain from selection is within CV noise. We note
the 15-feature RFE model as a more parsimonious option.
"""),
    md("## E3 · Class imbalance"),
    code("""
e3 = pd.read_csv(TABLES / "e3_class_imbalance.csv")
display(e3.pivot(index="model", columns="strategy", values="recall").round(3))
display(e3.pivot(index="model", columns="strategy", values="f1").round(3))
display(Image(FIGURES / "f08_e3_class_imbalance.png", width=1000))
"""),
    md("""
**Discussion E3.** ROC-AUC barely changes, because re-weighting shifts the scores rather than reordering
them. At the default threshold of 0.5, however, both **class weights and SMOTE raise recall, by
0.06–0.15 for most models** (only 0.02 for Gaussian NB), and F1 by about 0.02–0.04. For a screening tool, missing true cases is the costlier error, so this
matters. Class weights and SMOTE perform alike, so we prefer class weights: they are simpler, deterministic
and create no synthetic participants. In the final models the F1-optimal threshold plays the same role
for the four models that have no `class_weight` option.
"""),
    md("## E4 · Survey weights · E5 · Cross-cycle · E6 · Ablation"),
    code("""
e4 = pd.read_csv(TABLES / "e4_survey_weights.csv")
display(e4.pivot_table(index="model", columns=["training", "test_evaluation"], values="roc_auc").round(3))
e5 = pd.read_csv(TABLES / "e5_cross_cycle.csv")
display(e5[["model", "direction", "cv_auc_train_cycle", "roc_auc", "pr_auc", "brier"]].round(3))
e6 = pd.read_csv(TABLES / "e6_feature_group_ablation.csv")
display(e6.pivot(index="removed_group", columns="model", values="delta_auc").round(4))
display(Image(FIGURES / "f09_e4_e5_e6_sensitivity.png", width=1100))
"""),
    md("""
**Discussion E4.** Training with survey weights does not improve discrimination: it changes ROC-AUC by
−0.02 to +0.002. Every model scores lower when the *evaluation* is survey-weighted (≈ −0.025), meaning the
models discriminate somewhat less well in the population-weighted U.S. adult population than in the sample.
The unweighted model is kept as the main analysis, and population-level performance is reported as this
sensitivity result.

**Discussion E5.** Models trained on one cycle and tested on the other reach ROC-AUC 0.71–0.79 (LR / LDA /
SVM 0.76–0.79), close to their within-sample CV. The pipeline therefore **generalises across survey waves**
collected two years apart with separate field teams; a single random split cannot show this. Transfer is
better from 2013–14 to 2011–12, and the tree models lose the most.

**Discussion E6.** Removing the **sedentary-behaviour** group causes the largest loss (−0.006), followed by
the **intensity-distribution** group (−0.002). Removing the rhythm/timing group or the PCA/k-means phenotypes
changes nothing or slightly *improves* CV AUC (+0.001 to +0.002). So the predictive value of wrist
accelerometry lies in **how intense** and **how sedentary** a day is, not in *when* the activity happens. The
gains are small in absolute terms, as expected when age already dominates. They are consistent across all
three models.
"""),
]

# =====================================================================================
NB06 = [
    md("""
# 06 · Test-set evaluation, interpretation and discussion
The test split (20 %, untouched until now) is scored **once** with every tuned model. Uncertainty comes from
1,000 bootstrap resamples of the test set, and paired comparisons use DeLong's test (proposal §4.8).
"""),
    code(SETUP),
    code("""
if RUN_PIPELINE:
    from src.pipeline import evaluate_stage
    evaluate_stage.run()
head = pd.read_csv(TABLES / "headline_results_Set_B.csv", index_col=0)
display(Markdown("**Set B, test set.** Threshold-free metrics, plus metrics at each model's F1-optimal threshold (chosen on training data)."))
display(head.round(3))
for fs in ["Set 0", "Set A", "Set C", "Set D", "Set E"]:
    display(Markdown(f"**{fs}, test set.**"))
    display(pd.read_csv(TABLES / f"headline_results_{fs.replace(' ', '_')}.csv", index_col=0).round(3))
"""),
    code("""
display(pd.read_csv(TABLES / "test_roc_auc_by_feature_set.csv", index_col=0).round(3))
display(Image(FIGURES / "f05_roc_auc_forest.png", width=750))
display(Image(FIGURES / "f06_pr_auc_forest.png", width=750))
"""),
    code("""
display(Image(FIGURES / "f01_roc_pr_set_b_all_models.png", width=950))
display(Image(FIGURES / "f02_roc_pr_by_feature_set_top4.png", width=1000))
"""),
    md("## Statistical comparisons (DeLong test, paired bootstrap 95 % CI of the AUC difference)"),
    code("""
st = pd.read_csv(TABLES / "statistical_tests.csv")
display(st[st.comparison == "feature sets"].drop(columns="comparison").round(4))
display(st[st.comparison != "feature sets"][["a", "b", "auc_a", "auc_b", "diff_b_minus_a", "delong_p"]].round(4))
"""),
    code("""
display(Image(FIGURES / "f03_confusion_matrices_top4.png", width=1000))
display(Image(FIGURES / "f04_calibration_set_b.png", width=520))
"""),
    md("""
## Set E (watch + questionnaire + blood pressure, 27 columns)

Set E keeps the groups that raised training CV ROC-AUC: demographics, smoking, **watch features**
(total MIMS, wake- and sleep-wear minutes, resting pulse), family history, diet, self-rated health,
weight perception, self-reported BMI and blood pressure. Blood pressure is one of the five label
criteria, so part of Set E's gain comes from the label itself.
"""),
    code("""
display(Image(FIGURES / "f23_roc_pr_set_e_all_models.png", width=950))
display(Image(FIGURES / "f24_confusion_matrices_set_e_top4.png", width=1000))
display(Image(FIGURES / "f25_calibration_set_e.png", width=520))
"""),
    md("## Interpretation"),
    code("""
display(Image(FIGURES / "f10_feature_importance.png", width=1100))
pd.read_csv(TABLES / "importance_lr_odds_ratios.csv").head(15).round(3)
"""),
    md("""
## Discussion

**1. Performance.** On the held-out test set (n = 741), the best model, **logistic regression on Set B**,
reaches **ROC-AUC 0.814 (95 % CI 0.783–0.842)** and **PR-AUC 0.752** (no-skill 0.447). At its F1-optimal
threshold it reaches **recall 0.858, precision 0.621 and F1 0.721**. RF, LDA, SVM and GB are statistically
indistinguishable from it (DeLong p = 0.06–0.69). k-NN, the decision tree and Gaussian NB are significantly
worse (p < 0.003). Test AUCs are about 0.05 higher than the 5-fold CV AUCs for every model, a sign that
this particular test split is somewhat "easier". This is why we report CV, test and cross-cycle (E5)
results side by side rather than the test number alone.

**2. Does wearable data add value?** Yes. Going from demographics only (Set 0) to Set A raises test ROC-AUC
for LR by **+0.025 (95 % CI 0.010–0.039, DeLong p < 0.001)**, and the gain is significant for 7 of 8
models. Going from Set 0 to the full engineered Set B gives **+0.036 (0.021–0.052, p < 0.001)** for LR.
The step from Set A to Set B is smaller (+0.012 for LR, p = 0.03). For the other models it is not
statistically significant, so most of the benefit comes from basic accelerometer volume, with the
engineered intensity and sedentary features adding a modest further increment.

**3. Which behaviours matter.** Apart from age, the most important inputs in all three importance views are
**peak intensity** (peak 1-min and 30-min MIMS), the **intensity tertiles** (more minutes in the low band
raise risk) and **sedentary-behaviour patterns** (bout length, breaks per hour). These agree with the
ablation in E6. In the multivariable LR, `mean_sedentary_bout_min` has an odds ratio below 1, although
univariately longer bouts go with *higher* risk. This is a conditional effect: holding sedentary fraction
and breaks constant, it mostly reflects activity fragmentation. Coefficients of correlated features
should therefore not be read causally.

**4. Calibration and clinical use.** LR, LDA, SVM, RF and GB are well calibrated (Brier 0.177–0.180, curves
close to the diagonal). Gaussian NB is not (Brier 0.263). A recall of 0.86 means the model flags most
people with MetS **without a blood test or waist measurement**, using only a week of wrist-worn
accelerometry plus basic demographics. Precision of 0.62 means it is suited to *pre-screening*, which
would be followed by confirmatory clinical tests, not to diagnosis.

**5. Limitations.** The data are cross-sectional, so associations are not causal and reverse causation is
possible: illness can reduce activity. The cohort is restricted to the NHANES fasting subsample with complete
labels; E4 shows that performance is somewhat lower when evaluated with population weights. MIMS has no
validated sedentary cut-point; our threshold of 10 is an approximation, partly mitigated by the data-driven
tertiles. Step counts are not available, so the planned step-algorithm comparison was replaced by the
feature-group ablation (E6). A single 80/20 split is noisy, which is why we add CV and cross-cycle results.

**6. Contributions compared with existing work** (comparison table in `reports/tables/literature_comparison.tex`):
* **Leakage-safe design:** every data-dependent step, including intensity tertiles, PCA/k-means,
  feature selection and SMOTE, is fitted inside CV folds. No predictor is derived from the label
  components; many published NHANES models include waist or BMI, which are part of the label definition.
* **Correct and transparent wear processing:** minute-level wake-wear detection, validated against CDC
  `PAXWWMD` for 100 % of participants, with per-day features instead of a typical-day average.
* **Honest increment analysis:** nested feature sets and paired DeLong tests quantify how much
  accelerometry adds *beyond* demographics, rather than reporting a single AUC.
* **External-style validation across NHANES cycles (E5)** and survey-weighted sensitivity analysis (E4),
  both rarely reported in this literature.
"""),
    md("""
## 7. Future directions: from a research model to a production system (MLOps)

**Which model goes to production?** Five models are statistically tied on AUC (LR, LDA, SVM, RF, GB). A data
scientist then picks the *simplest* one in the tie: **logistic regression on Set B**. It is the best calibrated
(Brier 0.178), its odds ratios explain to a clinician *why* someone was flagged, and it is a few kilobytes in size.
LR on Set A (daily totals only) and on Set 0 (no wearable) stay in the registry as fallbacks for devices
that cannot provide minute-level data.

**Turning probabilities into decisions.** A company or clinic does not buy an AUC. It needs to know who to send
for a blood test and what that costs. The cell below converts the held-out predictions into operating
points per 1,000 people screened and into risk tiers. The threshold is a business decision: the cost of a
missed case is weighed against the cost of a confirmatory blood test.
"""),
    code("""
t = pd.read_parquet(PROCESSED / "test_predictions.parquet")
g = t[(t.feature_set == "Set B") & (t.model == "Logistic Regression")]
y, p = g.y_true.to_numpy(), g.y_proba.to_numpy()
rows = []
for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
    f = p >= th
    tp, fp, fn = (f & (y == 1)).sum(), (f & (y == 0)).sum(), (~f & (y == 1)).sum()
    k = 1000 / len(y)
    rows.append({"threshold": th, "flagged / 1000": round(f.sum() * k), "MetS caught": round(tp * k),
                 "MetS missed": round(fn * k), "false alarms": round(fp * k),
                 "recall": round(tp / (tp + fn), 3), "precision": round(tp / (tp + fp), 3)})
display(Markdown("**Operating points (LR, Set B, test set scaled to 1,000 people)**"))
display(pd.DataFrame(rows))

tiers = pd.qcut(g.y_proba, 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
display(Markdown("**Risk tiers: predicted vs observed MetS rate**"))
display(g.groupby(tiers, observed=True).agg(n=("y_true", "size"), predicted=("y_proba", "mean"),
                                           observed=("y_true", "mean")).round(3))
"""),
    code("""
display(Image(FIGURES / "f11_mlops_cycle.png", width=900))
"""),
    md("""
**The MLOps cycle.** In production the model sits inside a loop rather than a single train/test run:

1. **Ingest** a new week of wrist accelerometry plus demographics.
2. **Validate**: check the schema and MIMS range, and require ≥ 3 valid wear days. Bad data are rejected, not scored.
3. **Features**: apply the *same versioned sklearn pipeline* as in training, which removes training–serving skew.
   The leakage-safe pipeline we built (tertiles, PCA and k-means fitted inside the pipeline) is exactly what makes this possible.
4. **Score** with the champion model and return a risk % and a risk tier.
5. **Act**: refer the high tier for a confirmatory blood test.
6. **Feedback**: blood-test results come back as **new MetS labels**. Without this loop there are no labels in production.
7. **Monitor**:
   - feature drift (population stability index, PSI);
   - the share of users flagged;
   - rolling AUC and calibration once labels arrive;
   - recall by sex, age and ethnicity (fairness).
8. **Retrain** when PSI > 0.2, AUC drops by more than 0.03, or every *N* new labels. The new *challenger* must pass a
   CI quality gate (AUC ≥ 0.78, Brier ≤ 0.19, no subgroup recall drop) and a shadow period before it replaces the
   *champion*. Every version stays in the model registry for rollback.

Tooling: MLflow (experiments and model registry), DVC (data versions), FastAPI + Docker (serving),
GitHub Actions (tests + quality gate), Evidently or custom PSI reports (monitoring).

**How new data makes the models act better.**

| Step | What new data enables | Why |
|---|---|---|
| 1. Recalibration | Refit only the intercept and slope (Platt) on local labels | Corrects the prevalence shift (NHANES 45 % MetS vs. a new population, e.g. Sri Lanka). Cheap and safe, so it comes first |
| 2. Threshold re-optimisation | Re-pick the cut-off from observed costs and recall | Clinical budgets and prevalence differ by site |
| 3. Periodic refit | Retrain on pooled, time-weighted data | E5 (train 2011–12 → AUC 0.77–0.79 on 2013–14) shows drift is real but modest, so scheduled refits are enough |
| 4. More model capacity | Larger samples let GB/RF beat LR | The champion–challenger gate decides from data, not preference |
| 5. Active learning | Prioritise blood tests in the uncertain band (risk 0.4–0.6) | The most informative labels per test |
| 6. Unbiased feedback | Also test a small random sample of *unflagged* users | Otherwise only flagged people get labels and the loop biases itself |
| 7. Richer signals | Sleep and heart rate, longitudinal follow-up | Moves from detecting current MetS to predicting *future* MetS |

**Prerequisites before real deployment:**
- MIMS re-derived from raw consumer-device acceleration, since NHANES used an ActiGraph and watches do not output MIMS.
- A local validation study.
- Informed consent.
- Compliance with data-protection law (e.g. Sri Lanka PDPA 2022). The tool is positioned as a screening aid, not a diagnosis.

A realistic simulation is possible with the data we already have: train on cycle G (2011–12), then replay cycle H
(2013–14) in batches as "incoming data" through the monitor → retrain loop.
"""),
]

NOTEBOOKS = {
    "01_cohort_labels_wear.ipynb": NB01,
    "02_eda.ipynb": NB02,
    "03_feature_engineering.ipynb": NB03,
    "04_model_training.ipynb": NB04,
    "05_experiments.ipynb": NB05,
    "06_evaluation_discussion.ipynb": NB06,
}

COLAB_INTRO = md("""
# Machine-Learning-Based Prediction of Cardio-metabolic Risk Using Wearable Physical Activity Data
**Team CYLIX (Group 14) · EC5203 Machine Learning · Faculty of Engineering, University of Ruhuna**

This single notebook holds the complete project, with every discussion in Markdown: cohort and label
→ EDA → feature engineering → 8 classifiers on 6 feature sets (0, A, B, C, D, E) → experiments E2–E6 → test-set evaluation and
discussion. It runs on Google Colab (the first code cell clones the repository) or locally. By default it
reads the saved pipeline outputs. Set `RUN_PIPELINE = True` to recompute a stage (the full rebuild takes
about 30 minutes).

**Data:** NHANES 2011–2012 (G) and 2013–2014 (H): wrist accelerometer minute data (`PAXMIN`, MIMS),
demographics, examination and fasting laboratory files. **Methods:** classical machine learning only (no neural networks).
""")


def _kernel(nb):
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def build():
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nbf.write(_kernel(nbf.v4.new_notebook(cells=cells)), NB_DIR / name)
    # Colab: one notebook, setup cell once
    cells = [COLAB_INTRO, code(SETUP)]
    for cells_i in NOTEBOOKS.values():
        cells += [c for c in cells_i if not (c.cell_type == "code" and c.source.startswith("# --- Setup"))]
    nbf.write(_kernel(nbf.v4.new_notebook(cells=cells)), NB_DIR / "CYLIX_end_to_end_colab.ipynb")
    print("written:", ", ".join(list(NOTEBOOKS) + ["CYLIX_end_to_end_colab.ipynb"]))


if __name__ == "__main__":
    build()
