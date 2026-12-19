"""Live demo: predict the metabolic-syndrome risk of one person.

  python scripts/predict_one.py                        # random person from the test set
  python scripts/predict_one.py --seqn 62205           # a chosen participant
  python scripts/predict_one.py --seqn 62205 --set age=60 peak_1min_mims=90     # "what if" values
  python scripts/predict_one.py --simple --set age=55 total_mims=9000           # no minute data (Set A model)

The model is the final logistic regression, trained on the 2,960 training people.
This is a course demo, not a medical diagnosis.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from src.features.feature_sets import TARGET, columns_for  # noqa: E402
from src.models.pipeline import PROCESSED, load_dataset, load_split  # noqa: E402
from src.pipeline.experiments import tuned_params, tuned_pipeline  # noqa: E402

MODEL = "Logistic Regression"
TYPICAL = "typical (median / most common) training person"


def apply_changes(person: pd.DataFrame, changes: list[str], train: pd.DataFrame) -> pd.DataFrame:
    """Apply "name=value" pairs, refusing unknown names, categories and impossible numbers."""
    for item in changes:
        name, _, value = item.partition("=")
        if name not in person.columns or name.startswith(("hist_", "profile_")):
            ok = [c for c in person.columns if not c.startswith(("hist_", "profile_"))]
            sys.exit(f"Unknown feature '{name}'. Choose from: {', '.join(ok)}")
        if pd.api.types.is_numeric_dtype(train[name]):
            try:
                value = float(value)
            except ValueError:
                sys.exit(f"{name} needs a number, got '{value}'")
            low, high = train[name].min(), train[name].max()
            if not low <= value <= high:
                sys.exit(f"{name}={value:g} is outside the training range {low:g} to {high:g}")
        elif value not in set(train[name].dropna()):
            sys.exit(f"{name} must be one of: {', '.join(sorted(train[name].dropna().unique()))}")
        person[name] = value
    return person


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seqn", type=int, help="NHANES participant ID from the test set")
    ap.add_argument("--simple", action="store_true", help="Set A model, starts from a typical person")
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="change feature values")
    args = ap.parse_args()

    fs = "Set A" if args.simple else "Set B"
    data = load_dataset()
    X, Xt, y, _ = load_split(fs, data)
    model = tuned_pipeline(MODEL, tuned_params(fs)[MODEL], feature_set=fs).fit(X, y)
    s = pd.read_parquet(PROCESSED / "cv_results_summary.parquet")
    tau = float(s[(s.feature_set == fs) & (s.model == MODEL)].threshold_f1.iloc[0])

    if args.simple:
        person, who = X.mode().iloc[[0]].copy(), TYPICAL
        for c in columns_for(fs)["numeric"]:
            person[c] = X[c].median()
        person = person[X.columns].astype(X.dtypes.to_dict())
    else:
        seqn = args.seqn or int(np.random.default_rng().choice(Xt.index))
        if seqn not in Xt.index:
            sys.exit(f"SEQN {seqn} is not in the test set. Example IDs: {list(Xt.index[:5])}")
        person, who = Xt.loc[[seqn]].copy(), f"test participant {seqn}"
    person = apply_changes(person, args.set, X)
    risk = model.predict_proba(person)[0, 1]

    print(f"\nPerson        : {who}" + (f"  (changed: {', '.join(args.set)})" if args.set else ""))
    shown = ["age", "female", "smoking_status", "total_mims"] + ([] if args.simple else ["peak_1min_mims", "sedentary_fraction"])
    for c in shown:
        v = person[c].iloc[0]
        print(f"  {c:20s}{v if isinstance(v, str) else round(float(v), 2)}")
    print(f"\nPredicted risk: {risk:.1%}   [{'#' * round(risk * 30):<30}]")
    print(f"Decision      : {'HIGH RISK, refer for a blood test' if risk >= tau else 'not flagged'}  (threshold {tau:.1%})")

    # Logistic regression explains itself: coefficient x standardised value = push on the log-odds
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    push = pd.Series(clf.coef_[0] * (prep.transform(person).iloc[0] - prep.transform(X).mean()), index=prep.get_feature_names_out())
    print("\nBiggest reasons (compared with the average training person):")
    for name in push.abs().sort_values(ascending=False).index[:5]:
        print(f"  {name:28s}{'raises' if push[name] > 0 else 'lowers'} risk  ({push[name]:+.2f} log-odds)")
    if not args.simple and not args.set:
        print(f"\nTrue label    : {'metabolic syndrome' if data.loc[seqn, TARGET] == 1 else 'healthy'}")
    print("\nCourse demo only, not a medical diagnosis.\n")


if __name__ == "__main__":
    main()
