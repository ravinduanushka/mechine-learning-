"""Generate one notebook per classifier: notebooks/04_models/04a_... to 04h_...

    python -m src.pipeline.make_model_notebooks
    jupyter nbconvert --to notebook --execute --inplace notebooks/04_models/*.ipynb

Each notebook covers one model on the final feature set, Set D (change FEATURE_SET to
rerun on Set 0, A or B): what it is, its grid, the tuned
settings, an overfitting check (training vs CV vs test ROC-AUC), a validation
curve, test metrics at three thresholds, ROC / PR / confusion-matrix plots and
a short error analysis. The notebooks only read saved outputs and refit the
chosen model; they write nothing to reports/ or data/.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks" / "04_models"

MODELS = [
    ("04a", "logistic_regression", "Logistic Regression"),
    ("04b", "lda", "Linear Discriminant Analysis"),
    ("04c", "knn", "k-Nearest Neighbours"),
    ("04d", "svm", "Support Vector Machine"),
    ("04e", "decision_tree", "Decision Tree"),
    ("04f", "random_forest", "Random Forest"),
    ("04g", "gradient_boosting", "Gradient Boosting"),
    ("04h", "naive_bayes", "Gaussian Naive Bayes"),
]

SETUP = r'''# --- Setup: works locally (repo root, notebooks/ or notebooks/04_models/) and on Google Colab ---
import os, sys, ast, importlib, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and not Path("mechine-learning-").exists():
    !git clone -q https://github.com/ravinduanushka/mechine-learning-.git
    %cd mechine-learning-
    !pip -q install -r requirements.txt
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").exists())
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Markdown, display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
TABLES, PROCESSED = ROOT / "reports/tables", ROOT / "data/processed"
if not (PROCESSED / "analysis_dataset.parquet").exists():   # fresh clone: rebuild the data first
    from src.pipeline import data_stage
    data_stage.run()
'''

LOAD = r'''
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_validate, validation_curve
from src.evaluation.metrics import classification_metrics
from src.models.pipeline import (best_f1_threshold, build_pipeline, cv_splitter, load_dataset, load_split,
                                 oof_proba, tune, with_probabilities)

mod = importlib.import_module(f"src.models.{MODEL_FOLDER}")
NAME = mod.NAME
print(f"{NAME} ({mod.SHORT}) - family: {mod.FAMILY} - class_weight supported: {mod.SUPPORTS_CLASS_WEIGHT}")
print("Classifier with fixed settings:", mod.get_model())
grids = mod.PARAM_GRID if isinstance(mod.PARAM_GRID, list) else [mod.PARAM_GRID]
pd.DataFrame([{"hyperparameter": k.replace("clf__", ""), "values tried": v}
              for g in grids for k, v in g.items()])
'''

DATA = r'''
data = load_dataset()
X, Xt, y, yt = load_split(FEATURE_SET, data)
print(f"{FEATURE_SET}: {X.shape[1]} raw columns | train {len(X)} people (at risk {y.mean():.1%}) "
      f"| test {len(Xt)} people (at risk {yt.mean():.1%})")
'''

TUNE = r'''
# Sets 0 / A / B were tuned in the training stage (E1), Set D in the final evaluation (E12)
cvtab = pd.concat([pd.read_csv(TABLES / f) for f in ["e1_cv_results.csv", "e12_set_d_cv_results.csv"]
                   if (TABLES / f).exists()], ignore_index=True)
row = cvtab[(cvtab.model == NAME) & (cvtab.feature_set == FEATURE_SET)].iloc[0]
if RUN_TUNING:          # full GridSearchCV again (can take minutes for SVM / RF / GB)
    search = tune(FEATURE_SET, NAME, X, y)
    best_params = search.best_params_
    print(f"CV ROC-AUC {search.best_score_:.3f}")
else:                   # use the settings GridSearchCV chose (reports/tables/e1_cv_results.csv, e12_set_d_cv_results.csv)
    best_params = {f"clf__{k}": v for k, v in ast.literal_eval(row.best_params).items()}
print("Best settings:", {k.replace("clf__", ""): v for k, v in best_params.items()})
best_pipe = build_pipeline(FEATURE_SET, mod.get_model()).set_params(**best_params)

(cvtab[cvtab.model == NAME][["feature_set", "cv_roc_auc_mean", "cv_roc_auc_std", "best_params"]]
   .rename(columns={"cv_roc_auc_mean": "CV ROC-AUC", "cv_roc_auc_std": "SD"})
   .round(3).reset_index(drop=True))
'''

OVERFIT = r'''
cvres = cross_validate(best_pipe, X, y, cv=cv_splitter(), scoring="roc_auc",
                       return_train_score=True, n_jobs=-1)
final = with_probabilities(best_pipe).fit(X, y)
p_refit = final.predict_proba(Xt)[:, 1]

pred_file = "test_predictions_set_d.parquet" if FEATURE_SET == "Set D" else "test_predictions.parquet"
test = pd.read_parquet(PROCESSED / pred_file)
test = test[test.model == NAME]
if "feature_set" in test:
    test = test[test.feature_set == FEATURE_SET]
test = test.set_index("SEQN").loc[Xt.index]
p_test = test.y_proba.values             # the official test predictions used in every report table
print(f"Refit reproduces the saved test predictions: max difference {np.abs(p_refit - p_test).max():.2e}")

train_auc, cv_auc = cvres["train_score"].mean(), cvres["test_score"].mean()
test_auc = roc_auc_score(yt, p_test)
gap = train_auc - cv_auc
verdict = ("no meaningful overfitting" if gap < 0.03 else
           "mild overfitting" if gap < 0.08 else "clear overfitting")
display(pd.DataFrame({"ROC-AUC": [train_auc, cv_auc, test_auc],
                      "SD over folds": [cvres["train_score"].std(), cvres["test_score"].std(), np.nan]},
                     index=["Training folds", "Validation folds (5-fold CV)", "Test set"]).round(3))
print(f"Train - CV gap = {gap:.3f} -> {verdict}")
'''

VCURVE = r'''
vc = mod.VALIDATION_CURVE
train_s, val_s = validation_curve(best_pipe, X, y, param_name=vc["param"], param_range=vc["values"],
                                  cv=cv_splitter(), scoring="roc_auc", n_jobs=-1)
x = np.array(vc["values"], dtype=float)
fig, ax = plt.subplots(figsize=(7, 4))
for scores, label, colour in [(train_s, "Training", "#d95f02"), (val_s, "Cross-validation", "#1b9e77")]:
    m, s = scores.mean(1), scores.std(1)
    ax.plot(x, m, "o-", color=colour, label=label)
    ax.fill_between(x, m - s, m + s, color=colour, alpha=0.15)
chosen = best_params.get(vc["param"])
if isinstance(chosen, (int, float)) and not isinstance(chosen, bool):
    ax.axvline(chosen, ls="--", color="grey", label=f"chosen = {chosen}")
if vc["log_x"]:
    ax.set_xscale("log")
ax.set_xlabel(vc["param"].replace("clf__", "")); ax.set_ylabel("ROC-AUC")
ax.set_title(f"Validation curve - {NAME} ({FEATURE_SET})"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
pd.DataFrame({vc["param"].replace("clf__", ""): vc["values"], "train AUC": train_s.mean(1),
              "CV AUC": val_s.mean(1), "gap": train_s.mean(1) - val_s.mean(1)}).round(3)
'''

THRESH = r'''
oof = pd.read_parquet(PROCESSED / "oof_predictions.parquet")
oof = oof[(oof.model == NAME) & (oof.feature_set == FEATURE_SET)]
if len(oof):            # saved by the training stage (Sets 0 / A / B)
    y_oof, p_oof = oof.y_true.values, oof.y_proba.values
else:                   # Set D: recompute them, same 5 folds, training data only
    y_oof, p_oof = y.values, oof_proba(best_pipe, X, y)
fpr, tpr, th = roc_curve(y_oof, p_oof)                    # out-of-fold training data only
thresholds = {"F1-optimal (main analysis)": best_f1_threshold(y_oof, p_oof),
              "Youden J (balanced)": float(th[np.argmax(tpr - fpr)]),
              "Fixed 0.5": 0.5}
metrics = pd.DataFrame({name: {"threshold": tau, **classification_metrics(yt, p_test, tau)}
                        for name, tau in thresholds.items()}).T
metrics.round(3)
'''

PLOTS = r'''
fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
RocCurveDisplay.from_predictions(yt, p_test, ax=axes[0], name=mod.SHORT)
axes[0].plot([0, 1], [0, 1], "k--", lw=1); axes[0].set_title("ROC curve (test)")
PrecisionRecallDisplay.from_predictions(yt, p_test, ax=axes[1], name=mod.SHORT)
axes[1].axhline(yt.mean(), ls="--", color="k", lw=1, label="chance"); axes[1].set_title("Precision-recall (test)")
for ax, name in zip(axes[2:], ["F1-optimal (main analysis)", "Youden J (balanced)"]):
    tau = thresholds[name]
    ConfusionMatrixDisplay.from_predictions(yt, (p_test >= tau).astype(int), ax=ax, colorbar=False,
                                            display_labels=["Low risk", "At risk"], cmap="Blues")
    ax.set_title(f"{name}\nthreshold {tau:.2f}")
plt.tight_layout(); plt.show()
'''

ERRORS = r'''
tau = thresholds["F1-optimal (main analysis)"]
err = data.loc[Xt.index, ["age", "female", "race"]].assign(
    y_true=yt.values, y_pred=(p_test >= tau).astype(int))
err["age_group"] = pd.cut(err.age, [19, 39, 59, 120], labels=["20-39", "40-59", "60+"])
err["sex"] = err.female.map({0: "Male", 1: "Female"})

def rates(g):
    pos, neg = g[g.y_true == 1], g[g.y_true == 0]
    return pd.Series({"n": len(g), "at risk": int(len(pos)),
                      "missed (FN rate)": 1 - pos.y_pred.mean() if len(pos) else np.nan,
                      "false alarm (FP rate)": neg.y_pred.mean() if len(neg) else np.nan,
                      "accuracy": (g.y_true == g.y_pred).mean()})

for col in ["sex", "age_group", "race"]:
    display(err.groupby(col, observed=True).apply(rates).round(3))
cm = confusion_matrix(err.y_true, err.y_pred)
print(f"Missed at-risk people (FN): {cm[1, 0]} | false alarms (FP): {cm[0, 1]} "
      f"| at threshold {tau:.2f}")
'''

SUMMARY = r'''
yj = metrics.loc["Youden J (balanced)"]
display(Markdown(f"""
**{NAME} on {FEATURE_SET}:** CV ROC-AUC **{cv_auc:.3f}**, test ROC-AUC **{test_auc:.3f}**,
train-CV gap **{gap:.3f}** ({verdict}).
At the balanced (Youden J) threshold: accuracy **{yj.accuracy:.3f}**, precision **{yj.precision:.3f}**,
recall **{yj.recall:.3f}**, F1 **{yj.f1:.3f}**, balanced accuracy **{yj.balanced_accuracy:.3f}**.
The seed-42 test split is favourable: repeated 5-fold CV of the final LR gives 0.776 ± 0.018 on Set D
(0.767 on Set B) against 0.814 on this test set, so the CV value is the better guide to new people.
"""))
'''


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def notebook(prefix: str, folder: str, name: str) -> nbf.NotebookNode:
    readme = (ROOT / "src" / "models" / folder / "README.md").read_text(encoding="utf-8")
    readme = readme.split("## Files")[0].strip()        # explanation part only
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(f"""
# {prefix} · {name}
**Team CYLIX (Group 14) · EC5203 Machine Learning · University of Ruhuna**

One of eight model notebooks (`notebooks/04_models/`). The model code lives in
`src/models/{folder}/` (`model.py`, `grid.py`, `README.md`). The comparison of all eight
models stays in `notebooks/04_model_training.ipynb`.
"""),
        md(readme.replace("# ", "## ", 1)),
        code(SETUP),
        code(f'MODEL_FOLDER = "{folder}"\nFEATURE_SET = "Set D"   # final set; or "Set 0", "Set A", "Set B"\n'
             "RUN_TUNING = False      # True = run GridSearchCV again instead of reading the saved best settings"),
        md("## 1. Model and hyperparameter grid"),
        code(LOAD),
        md("## 2. Data (same stratified 80/20 split as every other notebook)"),
        code(DATA),
        md("""
## 3. Tuning result
GridSearchCV picked the settings with the highest mean 5-fold CV ROC-AUC on the training set.
The table shows the result on every feature set it was tuned on (Set D is the final one).
"""),
        code(TUNE),
        md("""
## 4. Overfitting check
Compare ROC-AUC on the data the model was trained on with ROC-AUC on data it did not see.
A large train - CV gap means the model memorises the training data.
"""),
        code(OVERFIT),
        md(f"""
## 5. Validation curve
One hyperparameter is swept while the others stay at their best values. Where the training curve
rises but the CV curve falls, the model starts to overfit; where both are low, it underfits.
"""),
        code(VCURVE),
        md("""
## 6. Test metrics at three thresholds
ROC-AUC, PR-AUC and Brier do not depend on the threshold. Accuracy, precision, recall and F1 do.
Both tuned thresholds are chosen on **out-of-fold training predictions**, never on the test set:
- **F1-optimal** (main analysis): favours recall, so fewer at-risk people are missed.
- **Youden J**: maximises recall + specificity, so both classes are treated equally and the
  metrics are balanced.
"""),
        code(THRESH),
        md("## 7. ROC curve, precision-recall curve and confusion matrices (test set)"),
        code(PLOTS),
        md("""
## 8. Error analysis
Who does the model miss (false negatives) and who does it flag wrongly (false positives)?
"""),
        code(ERRORS),
        md("## 9. Summary"),
        code(SUMMARY),
    ]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for prefix, folder, name in MODELS:
        path = NB_DIR / f"{prefix}_{folder}.ipynb"
        nbf.write(notebook(prefix, folder, name), path)
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
