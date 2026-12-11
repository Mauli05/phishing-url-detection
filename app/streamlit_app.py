"""Streamlit UI: check URLs, batch-score a list, review model metrics.   Run: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.predict import PhishingURLDetector  # noqa: E402

st.set_page_config(page_title="Phishing URL Detector", page_icon="🎣", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def get_detector() -> PhishingURLDetector:
    if not config.BUNDLE_PATH.exists():
        from src.train import run
        run()
    return PhishingURLDetector()


det = get_detector()
st.title("🎣 Real-Time Phishing & Malicious URL Detection")
st.caption("Char n-gram logistic regression + lexical-feature XGBoost, stacked · domain-grouped evaluation")

ICON = {"phishing": "🚫", "suspicious": "⚠️", "safe": "✅"}
EXAMPLES = ["http://paypal.com.verify-account.xyz/login", "https://sbi-kyc-update.online/kyc.php",
            "https://www.amazon.in/deals", "https://sites.google.com/view/hdfc-netbanking-verify",
            "http://185.22.11.9/irctc/refund.php", "https://bit.ly/3xYz9Ab", "https://github.com/login"]

tab1, tab2, tab3 = st.tabs(["Check a URL", "Batch check", "Model metrics"])
with tab1:
    url = st.text_input("URL to check", value=EXAMPLES[0])
    st.caption("Examples: " + " · ".join(f"`{e}`" for e in EXAMPLES[1:]))
    if url:
        r = det.check(url)
        msg = f"{ICON[r['verdict']]} **{r['verdict'].upper()}** — phishing probability {r['probability']:.1%}"
        {"phishing": st.error, "suspicious": st.warning, "safe": st.success}[r["verdict"]](msg)
        c1, c2, c3 = st.columns(3)
        c1.metric("Ensemble", f"{r['probability']:.3f}")
        c2.metric("Char n-gram model", f"{r['char_model']:.3f}")
        c3.metric("Feature model", f"{r['feature_model']:.3f}")
        if r["reasons"]:
            st.markdown("**Why:**\n" + "\n".join(f"- {x}" for x in r["reasons"]))

with tab2:
    txt = st.text_area("One URL per line", "\n".join(EXAMPLES), height=180)
    up = st.file_uploader("…or a CSV with a `url` column", type=["csv"])
    urls = pd.read_csv(up)["url"].astype(str).tolist() if up else [u.strip() for u in txt.splitlines() if u.strip()]
    if urls and st.button("Check all", type="primary"):
        res = pd.DataFrame(det.check_many(urls[:5000]))
        res["reasons"] = res["reasons"].map("; ".join)
        st.bar_chart(res["verdict"].value_counts())
        st.dataframe(res)
        st.download_button("Download results", res.to_csv(index=False), "url_verdicts.csv")

with tab3:
    mp = config.REPORTS_DIR / "metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        st.write(f"Decision threshold: **{m['threshold']:.3f}** (best out-of-fold F1)")
        for split in ("test", "future"):
            if split in m:
                st.markdown(f"**{split.title()} set** (n={m[split]['n']:,})")
                st.dataframe(pd.DataFrame({k: v for k, v in m[split].items() if k != "n"}).T.style.format("{:.4f}", na_rep="-"))
        st.markdown("**Top lexical features (XGBoost importance)**")
        st.bar_chart(pd.Series(m["top_features"]))
    else:
        st.info("Run `python -m src.train` first.")
