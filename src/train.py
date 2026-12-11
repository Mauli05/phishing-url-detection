"""Train and evaluate the phishing URL detector.

    python -m src.train                                       # bundled sample
    python -m src.train --csv data/raw/phiusiil.csv --url-col URL --label-col label --phish-value 0

Evaluation uses (1) a test set split BY REGISTERED DOMAIN (no domain in both train and test)
and (2) a "future" set: the most recent days of collected URLs (temporal generalisation).
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit

from . import config
from .features import registered_domain
from .models import URLEnsemble

log = logging.getLogger("url.train")


def load(csv, url_col="url", label_col="label", phish_value=1, date_col="collected_on") -> pd.DataFrame:
    df = pd.read_csv(csv)
    df = df.rename(columns={url_col: "url"})
    df["label"] = (df[label_col] == phish_value).astype(int)
    df = df.dropna(subset=["url"]).drop_duplicates("url").reset_index(drop=True)
    df["domain"] = df["url"].map(registered_domain)
    if date_col in df.columns:
        df["date"] = pd.to_datetime(df[date_col])
    log.info("loaded %d urls, %.1f%% phishing, %d registered domains", len(df), 100 * df.label.mean(), df.domain.nunique())
    return df


def metrics_at(y, p, thr) -> dict:
    pred = (p >= thr).astype(int)
    return {"precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "fpr": float(pred[y == 0].mean()) if (y == 0).any() else None,
            "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
            "pr_auc": float(average_precision_score(y, p)) if len(set(y)) > 1 else None}


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def best_f1_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def run(csv=config.SAMPLE_CSV, url_col="url", label_col="label", phish_value=1, out_bundle=config.BUNDLE_PATH) -> dict:
    t0 = time.time()
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    df = load(csv, url_col, label_col, phish_value)

    future = pd.DataFrame()
    if "date" in df.columns:
        cutoff = df["date"].max() - pd.Timedelta(days=config.FUTURE_DAYS)
        future = df[df["date"] > cutoff].reset_index(drop=True)
        df = df[df["date"] <= cutoff].reset_index(drop=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=config.RANDOM_STATE)
    tr_idx, te_idx = next(gss.split(df, groups=df["domain"]))
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    log.info("train=%d test=%d future=%d (no shared registered domains)", len(train), len(test), len(future))

    ens = URLEnsemble().fit(train["url"], train["label"].to_numpy(), train["domain"])
    thr = best_f1_threshold(train["label"].to_numpy(), ens.meta.predict_proba(ens.oof_)[:, 1])
    log.info("decision threshold (best OOF F1): %.3f", thr)

    res = {"threshold": thr}
    for name, part in (("test", test), ("future", future)):
        if part.empty:
            continue
        y = part["label"].to_numpy()
        pc, pf, _ = ens.base_probas(part["url"])
        pe = ens.meta.predict_proba(np.c_[pc, pf])[:, 1]
        res[name] = {"char_ngram_logreg": metrics_at(y, pc, 0.5), "feature_xgboost": metrics_at(y, pf, 0.5),
                     "ensemble": metrics_at(y, pe, thr), "n": int(len(y))}
        part = part.assign(p=pe)
        errs = part[(part.p >= thr) != (part.label == 1)].sort_values("p", ascending=False)
        errs[["url", "label", "p"]].head(40).to_csv(config.REPORTS_DIR / f"errors_{name}.csv", index=False)
    imp = pd.Series(ens.feat_model.feature_importances_, index=ens.feat_model.feature_names_in_)
    res["top_features"] = imp.sort_values(ascending=False).head(12).round(4).to_dict()
    res["train_seconds"] = round(time.time() - t0, 1)

    joblib.dump({"model": ens, "threshold": thr, "version": "1.0.0"}, out_bundle)
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(res, indent=2))
    for name in ("test", "future"):
        if name in res:
            e = res[name]["ensemble"]
            log.info("%-6s ensemble: precision=%.4f recall=%.4f f1=%.4f fpr=%s pr_auc=%s | char-only f1=%.4f | "
                     "features-only f1=%.4f", name, e["precision"], e["recall"], e["f1"], _fmt(e["fpr"]),
                     _fmt(e["pr_auc"]), res[name]["char_ngram_logreg"]["f1"], res[name]["feature_xgboost"]["f1"])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(config.SAMPLE_CSV))
    ap.add_argument("--url-col", default="url")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--phish-value", default="1", help="value of label-col meaning phishing (PhiUSIIL uses 0)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    pv = int(args.phish_value) if args.phish_value.lstrip("-").isdigit() else args.phish_value
    run(args.csv, args.url_col, args.label_col, pv)


if __name__ == "__main__":
    main()
