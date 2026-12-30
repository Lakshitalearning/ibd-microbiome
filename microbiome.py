"""Load HMP2 tables, check sample quality, train and evaluate classifiers."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import DMatrix, XGBClassifier

LABELS = ["CD", "UC", "nonIBD"]


def load(profiles, metadata, compression="infer"):
    """Return (species table: samples x species, metadata for the same samples)."""
    tax = pd.read_csv(profiles, sep="\t", index_col=0, compression=compression)
    species = tax.index.str.contains(r"\|s__") & ~tax.index.str.contains(r"\|t__")
    tax = tax[species].T
    tax.index = tax.index.str.replace(r"(_profile|_taxonomic_profile)$", "", regex=True)
    tax.columns = [c.split("|s__")[-1] for c in tax.columns]

    meta = pd.read_csv(metadata, low_memory=False)
    need = {"External ID", "Participant ID", "diagnosis", "data_type"}
    if need - set(meta.columns):
        raise ValueError(f"Metadata is missing columns: {need - set(meta.columns)}")
    meta = meta[meta["data_type"] == "metagenomics"].set_index("External ID")
    if tax.shape[1] == 0:
        raise ValueError("No species-level rows (containing |s__) in the profiles file.")
    if not tax.index.isin(meta.index).any():
        raise ValueError(f"No sample IDs match. Profiles e.g. {list(tax.index[:3])}; "
                         f"metadata e.g. {list(meta.index[:3])}")
    return tax, meta[["Participant ID", "diagnosis"]]


def quality_check(tax, meta):
    """One row per profiled sample with a PASS or the reason it was excluded."""
    log = pd.DataFrame(index=tax.index)
    log["participant"] = meta["Participant ID"].groupby(level=0).first().reindex(tax.index)
    log["diagnosis"] = meta["diagnosis"].groupby(level=0).first().reindex(tax.index)
    log["species_detected"] = (tax > 0).sum(axis=1)
    log["status"] = "PASS"
    log.loc[log["species_detected"] < 10, "status"] = "FAIL: fewer than 10 species"
    log.loc[tax.duplicated(), "status"] = "FAIL: duplicate profile"
    log.loc[~log["diagnosis"].isin(LABELS), "status"] = "FAIL: no valid diagnosis"
    log.loc[log["participant"].isna(), "status"] = "FAIL: no participant ID"
    log.index.name = "sample_id"
    return log


class PrevalenceCLR(BaseEstimator, TransformerMixin):
    """Keep species seen in enough TRAINING samples, then centred log-ratio."""

    def __init__(self, min_prevalence=0.1, pseudocount=1e-4):
        self.min_prevalence = min_prevalence
        self.pseudocount = pseudocount

    def fit(self, X, y=None):
        self.keep_ = (X > 0).mean(axis=0) >= self.min_prevalence
        self.names_ = list(X.columns[self.keep_])
        return self

    def transform(self, X):
        logged = np.log(X.loc[:, self.names_] + self.pseudocount)
        return logged.sub(logged.mean(axis=1), axis=0)


def models():
    return {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced",
            random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, random_state=42),
    }


def fit_one(name, model, X, y):
    pipe = Pipeline([("prep", PrevalenceCLR()), ("model", clone(model))])
    kwargs = {}
    if name == "XGBoost":
        kwargs["model__sample_weight"] = compute_sample_weight("balanced", y)
    return pipe.fit(X, y, **kwargs)


def run(tax, meta):
    log = quality_check(tax, meta)
    good = log[log["status"] == "PASS"]
    X = tax.loc[good.index]
    enc = LabelEncoder()
    y = enc.fit_transform(good["diagnosis"])
    groups = good["participant"].to_numpy()
    # All samples from one patient stay in the same fold.
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))

    scores, confusion = [], {}
    for name, model in models().items():
        pred = np.empty_like(y)
        for train, test in folds:
            pred[test] = fit_one(name, model, X.iloc[train], y[train]).predict(X.iloc[test])
        scores.append({"model": name,
                       "balanced_accuracy": balanced_accuracy_score(y, pred),
                       "macro_f1": f1_score(y, pred, average="macro")})
        confusion[name] = pd.DataFrame(
            confusion_matrix(y, pred), index=enc.classes_, columns=enc.classes_)
    scores = pd.DataFrame(scores).set_index("model")

    best = scores.drop("Baseline")["balanced_accuracy"].idxmax()
    final = fit_one(best, models()[best], X, y)
    Z = final["prep"].transform(X)
    if best == "XGBoost":
        # XGBoost computes SHAP values itself; some shap versions cannot read its models.
        contribs = final["model"].get_booster().predict(DMatrix(Z), pred_contribs=True)
        values = contribs[:, :, :-1].transpose(0, 2, 1)  # samples x species x classes
    else:
        values = shap.TreeExplainer(final["model"]).shap_values(Z)
        values = np.stack(values, axis=-1) if isinstance(values, list) else np.asarray(values)
    importance = pd.DataFrame(np.abs(values).mean(axis=0), index=Z.columns, columns=enc.classes_)
    importance = importance.loc[importance.sum(axis=1).sort_values(ascending=False).index]
    return {"log": log, "scores": scores, "confusion": confusion, "best": best,
            "importance": importance, "patients": good["participant"].nunique()}


def save_results(r, folder="results"):
    """Save summary tables (no per-sample rows) for the deployed app."""
    out = Path(folder)
    out.mkdir(exist_ok=True)
    r["scores"].to_csv(out / "scores.csv")
    r["confusion"][r["best"]].to_csv(out / "confusion.csv")
    r["importance"].head(30).to_csv(out / "importance.csv")
    r["log"]["status"].value_counts().to_csv(out / "qc_summary.csv")
    info = {"best": r["best"], "patients": int(r["patients"]),
            "samples": int((r["log"]["status"] == "PASS").sum())}
    (out / "info.json").write_text(json.dumps(info))


def load_results(folder="results"):
    out = Path(folder)
    if not (out / "info.json").exists():
        return None
    r = json.loads((out / "info.json").read_text())
    for name in ["scores", "confusion", "importance", "qc_summary"]:
        r[name] = pd.read_csv(out / f"{name}.csv", index_col=0)
    return r