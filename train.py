"""Pipeline: SQL features -> K-Means segments -> XGBoost churn model -> SHAP drivers -> retention simulation.

    python -m churn.train        (with PYTHONPATH=src)
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (FIGURE_DIR, N_SEGMENTS, OFFER_COST_MONTHS, REPORT_DIR, SAVE_RATE, SEED,
                     SEGMENT_FEATURES, VALUE_MONTHS)
from .data import load

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NUMERIC = ["tenure", "monthly_charges", "total_charges", "avg_monthly_spend", "price_increase", "n_services",
           "n_support_services", "contract_months", "senior_citizen", "has_partner", "has_dependents",
           "paperless_billing", "auto_pay", "pays_electronic_check", "phone_service", "multiple_lines",
           "online_security", "online_backup", "device_protection", "tech_support", "streaming_tv",
           "streaming_movies", "tenure_score", "engagement_score", "monetary_score"]


# ----------------------------------------------------------------------------- segmentation
def name_segment(p: pd.Series) -> str:
    tenure = "Long-tenure" if p["tenure"] >= 40 else "Mid-tenure" if p["tenure"] >= 15 else "New"
    spend = "high-spend" if p["monthly_charges"] >= 80 else "mid-spend" if p["monthly_charges"] >= 45 else "low-spend"
    contract = "contract" if p["contract_months"] >= 12 else "month-to-month"
    return f"{tenure}, {spend}, {contract}"


def segment(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    X = StandardScaler().fit_transform(df[SEGMENT_FEATURES])
    silhouette = {}
    for k in range(2, 9):
        labels = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X)
        silhouette[k] = float(silhouette_score(X, labels, sample_size=5_000, random_state=SEED))
    km = KMeans(n_clusters=N_SEGMENTS, n_init=20, random_state=SEED).fit(X)
    df = df.assign(segment_id=km.labels_)
    profile = df.groupby("segment_id").agg(
        customers=("customer_id", "size"), tenure=("tenure", "mean"), n_services=("n_services", "mean"),
        monthly_charges=("monthly_charges", "mean"), contract_months=("contract_months", "mean"),
        auto_pay=("auto_pay", "mean"), churn_rate=("churned", "mean"),
    )
    profile["share"] = profile["customers"] / len(df)
    names = profile.apply(name_segment, axis=1)
    dup = names.duplicated(keep=False)
    names[dup] = names[dup] + " #" + names[dup].index.astype(str)  # keep names unique
    profile["segment"] = names
    profile = profile.sort_values("churn_rate", ascending=False)
    return df.merge(profile[["segment"]], left_on="segment_id", right_index=True), profile, silhouette


# ----------------------------------------------------------------------------- churn model
def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERIC].astype(float)
    dummies = pd.get_dummies(df["internet_service"], prefix="internet", dtype=float)
    return pd.concat([X, dummies], axis=1)


def xgb_model(n_estimators: int = 400) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(n_estimators=n_estimators, learning_rate=0.03, max_depth=3, min_child_weight=5,
                             subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss",
                             n_jobs=-1, random_state=SEED)


def metrics(y, p, threshold) -> dict:
    pred = (p >= threshold).astype(int)
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "threshold": float(threshold), "precision": float(precision_score(y, pred)),
            "recall": float(recall_score(y, pred)), "f1": float(f1_score(y, pred)),
            "flagged_share": float(pred.mean())}


def campaign_value(y: np.ndarray, monthly: np.ndarray, target: np.ndarray) -> dict:
    """Expected outcome of giving targeted customers one free month (assumptions in config.py)."""
    saved = SAVE_RATE * (target & (y == 1))
    revenue_kept = float((saved * monthly * VALUE_MONTHS).sum())
    cost = float((target * monthly * OFFER_COST_MONTHS).sum())
    churners = int(y.sum())
    return {"targeted": int(target.sum()), "churners_reached": int((target & (y == 1)).sum()),
            "expected_saves": float(saved.sum()), "churn_reduction_pct": float(saved.sum() / churners * 100),
            "revenue_retained": revenue_kept, "offer_cost": cost, "net_value": revenue_kept - cost}


def plot_shap(contrib: np.ndarray, X: pd.DataFrame, path) -> list[dict]:
    mean_abs = np.abs(contrib).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:12]
    # direction: does a higher feature value push churn risk up or down?
    direction = [np.corrcoef(X.iloc[:, i], contrib[:, i])[0, 1] if X.iloc[:, i].std() > 0 else 0 for i in order]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh([X.columns[i] for i in order][::-1], mean_abs[order][::-1],
            color=["#c53030" if d > 0 else "#2b6cb0" for d in direction][::-1])
    ax.set_xlabel("Mean |SHAP value| (log-odds of churn)")
    ax.set_title("Churn drivers (red: higher value raises risk, blue: lowers it)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [{"feature": X.columns[i], "mean_abs_shap": float(mean_abs[i]),
             "higher_value_raises_risk": bool(d > 0)} for i, d in zip(order, direction)]


def plot_segments(profile: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    p = profile.sort_values("churn_rate")
    ax.barh(p["segment"], p["churn_rate"] * 100, color="#2b6cb0")
    for i, (rate, share) in enumerate(zip(p["churn_rate"], p["share"])):
        ax.text(rate * 100 + 0.8, i, f"{rate:.0%} churn, {share:.0%} of base", va="center", fontsize=8)
    ax.set_xlabel("Churn rate (%)")
    ax.set_xlim(0, max(p["churn_rate"]) * 100 + 32)
    ax.set_title("K-Means customer segments")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    print(f"{len(df):,} customers, churn rate {df['churned'].mean():.1%}")

    df, profile, silhouette = segment(df)
    plot_segments(profile, FIGURE_DIR / "segments.png")
    print(profile.round(2).to_string())

    X, y = design_matrix(df), df["churned"].to_numpy()
    X_tr, X_te, y_tr, y_te, df_tr, df_te = train_test_split(X, y, df, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5_000, C=0.5))
    xg = xgb_model()
    oof = {name: cross_val_predict(m, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
           for name, m in (("logreg", lr), ("xgboost", xg))}

    # Threshold chosen on out-of-fold training predictions: the most profitable cut-off for the campaign.
    monthly_tr = df_tr["monthly_charges"].to_numpy()
    grid = np.linspace(0.1, 0.9, 81)
    net = [campaign_value(y_tr, monthly_tr, oof["xgboost"] >= t)["net_value"] for t in grid]
    threshold = float(grid[int(np.argmax(net))])

    lr.fit(X_tr, y_tr)
    xg.fit(X_tr, y_tr)
    p_lr, p_xg = lr.predict_proba(X_te)[:, 1], xg.predict_proba(X_te)[:, 1]
    results = {
        "Logistic Regression": {"cv_roc_auc": float(roc_auc_score(y_tr, oof["logreg"])), **metrics(y_te, p_lr, threshold)},
        "XGBoost": {"cv_roc_auc": float(roc_auc_score(y_tr, oof["xgboost"])), **metrics(y_te, p_xg, threshold)},
    }

    contrib = xg.get_booster().predict(xgb.DMatrix(X_te), pred_contribs=True)[:, :-1]
    drivers = plot_shap(contrib, X_te, FIGURE_DIR / "shap_drivers.png")

    monthly_te = df_te["monthly_charges"].to_numpy()
    target = p_xg >= threshold
    rng = np.random.default_rng(SEED)
    random_target = np.zeros(len(y_te), dtype=bool)
    random_target[rng.choice(len(y_te), int(target.sum()), replace=False)] = True
    everyone = np.ones(len(y_te), dtype=bool)
    campaign = {
        "model_targeted": campaign_value(y_te, monthly_te, target),
        "random_same_size": campaign_value(y_te, monthly_te, random_target),
        "everyone": campaign_value(y_te, monthly_te, everyone),
        "assumptions": {"offer_cost_months": OFFER_COST_MONTHS, "save_rate": SAVE_RATE,
                        "value_months": VALUE_MONTHS},
    }
    campaign["cost_saving_vs_everyone_pct"] = (1 - campaign["model_targeted"]["offer_cost"]
                                               / campaign["everyone"]["offer_cost"]) * 100

    seg_test = df_te.assign(risk=p_xg).groupby("segment").agg(
        customers=("customer_id", "size"), churn_rate=("churned", "mean"), mean_risk=("risk", "mean"),
        flagged_share=("risk", lambda r: float((r >= threshold).mean())))

    report = {
        "data": {"customers": int(len(df)), "churn_rate": float(df["churned"].mean()),
                 "train": int(len(y_tr)), "test": int(len(y_te))},
        "segmentation": {"k": N_SEGMENTS, "silhouette_by_k": silhouette,
                         "profiles": profile.reset_index().round(4).to_dict(orient="records")},
        "models": results,
        "churn_drivers": drivers,
        "campaign": campaign,
        "risk_by_segment_test": seg_test.reset_index().round(4).to_dict(orient="records"),
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("models", "campaign")}, indent=2))
    print(json.dumps(drivers[:6], indent=2))


if __name__ == "__main__":
    main()
