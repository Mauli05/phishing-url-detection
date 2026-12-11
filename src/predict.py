"""Check URLs: probability, verdict (safe / suspicious / phishing) and human-readable reasons.

    python -m src.predict "http://paypal.com.verify-account.xyz/login" https://www.wikipedia.org
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from . import config
from .features import registered_domain

REASONS = {
    "has_ip_host": "uses an IP address instead of a domain name",
    "has_at": "contains '@' in the host part (real destination is hidden)",
    "is_punycode": "punycode / look-alike characters in the domain",
    "has_non_ascii": "non-ASCII (homoglyph) characters",
    "is_shortener": "URL shortener hides the real destination",
    "is_free_hosting": "hosted on a free site-builder / cloud-hosting domain",
    "suspicious_tld": "TLD frequently abused in phishing",
    "num_suspicious_words": "contains lure words (login, verify, kyc, …)",
    "brand_not_registered_domain": "mentions a brand that does not own this domain",
    "brand_in_subdomain_or_path": "brand name placed in subdomain/path",
    "num_subdomains": "many subdomains",
    "num_hyphens_host": "many hyphens in the host name",
    "domain_entropy": "random-looking domain name",
    "wp_path": "phishing kit path inside a (compromised) WordPress site",
    "is_https": "HTTPS status",
    "url_len": "unusually long URL",
    "host_len": "long host name",
    "path_len": "long path",
    "query_len": "long query string",
    "num_dots_host": "many dots in host name",
    "num_digits_host": "digits in the host name",
    "digit_ratio_url": "many digits in the URL",
    "num_path_segments": "deep path",
    "num_params": "many query parameters",
    "num_special": "many special characters",
    "has_port": "non-standard port",
    "has_double_slash_path": "'//' redirect trick in path",
    "brand_in_url": "mentions a well-known brand",
    "domain_len": "unusual domain length",
    "longest_token": "very long random token",
    "num_tokens": "many URL tokens",
    "php_or_html_file": "points to a .php/.html page (typical phishing kit)",
}


def load_trusted(path=config.TRUSTED_DOMAINS_FILE) -> set[str]:
    p = Path(path)
    if not p.exists():
        return set()
    return {ln.strip().lower() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


class PhishingURLDetector:
    def __init__(self, bundle_path: str | Path = config.BUNDLE_PATH, allowlist=None):
        b = joblib.load(bundle_path)
        self.model, self.threshold = b["model"], b["threshold"]
        self.allowlist = set(allowlist or config.ALLOWLIST) | load_trusted()

    def verdict(self, p: float) -> str:
        if p >= self.threshold:
            return "phishing"
        return "suspicious" if p >= self.threshold * config.SUSPICIOUS_FACTOR else "safe"

    def check_many(self, urls: list[str], top_n: int = 3) -> list[dict]:
        pc, pf, X = self.model.base_probas(urls)
        pe = self.model.meta.predict_proba(np.c_[pc, pf])[:, 1]
        contrib = self.model.feature_contributions(X)
        out = []
        for i, url in enumerate(urls):
            res = {"url": url, "probability": round(float(pe[i]), 4), "verdict": self.verdict(float(pe[i])),
                   "char_model": round(float(pc[i]), 4), "feature_model": round(float(pf[i]), 4)}
            if registered_domain(url) in self.allowlist and not X.loc[i, "is_free_hosting"]:
                out.append({**res, "verdict": "safe", "reasons": ["domain is on the trusted / allow list"]})
                continue
            order = np.argsort(-contrib[i])
            reasons = [REASONS.get(X.columns[j], X.columns[j]) for j in order[:top_n]
                       if contrib[i, j] > 0.15 and X.iloc[i, j] != 0]
            if X.loc[i, "is_shortener"] and res["verdict"] == "phishing":
                res["verdict"] = "suspicious"   # destination unknown: expand the link (sandboxed) and re-check
                reasons = ["shortened link - expand it safely and check the real destination"] + reasons
            out.append({**res, "reasons": reasons})
        return out

    def check(self, url: str) -> dict:
        return self.check_many([url])[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("urls", nargs="+")
    args = ap.parse_args()
    det = PhishingURLDetector()
    for r in det.check_many(args.urls):
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
