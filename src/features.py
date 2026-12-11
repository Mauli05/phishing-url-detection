"""Lexical URL features (no network calls) + URL normalisation."""
from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import unquote, urlsplit

import pandas as pd
import tldextract

from . import config

# Offline extractor: uses the public-suffix snapshot bundled with tldextract (no HTTP request at runtime).
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
TOKEN_RE = re.compile(r"[/\.\-_?=&:@~%+]+")


def normalise(url: str) -> str:
    """Lower-case scheme/host, add a scheme if missing, drop default ports and trailing slash."""
    url = str(url).strip()
    if "://" not in url:
        url = "http://" + url
    p = urlsplit(url)
    host = (p.hostname or "").lower()
    port = f":{p.port}" if p.port and p.port not in (80, 443) else ""
    userinfo = (p.username + "@") if p.username else ""
    path = p.path.rstrip("/") if p.path != "/" else ""
    out = f"{p.scheme.lower()}://{userinfo}{host}{port}{path}"
    return out + (f"?{p.query}" if p.query else "")


def registered_domain(url: str) -> str:
    host = urlsplit(url if "://" in url else "http://" + url).hostname or ""
    if IP_RE.match(host):
        return host
    ext = _EXTRACT(host)
    return f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain


def shannon(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def url_features(url: str) -> dict:
    u = normalise(url)
    p = urlsplit(u)
    host = p.hostname or ""
    ext = _EXTRACT(host)
    reg = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
    low = unquote(u).lower()
    path_q = (p.path + "?" + p.query).lower()
    tokens = [t for t in TOKEN_RE.split(low) if t]
    brands_in_url = [b for b in config.BRANDS if b in low]
    brand_in_domain = any(b in ext.domain for b in brands_in_url)
    return {
        "url_len": len(u),
        "host_len": len(host),
        "path_len": len(p.path),
        "query_len": len(p.query),
        "num_dots_host": host.count("."),
        "num_hyphens_host": host.count("-"),
        "num_digits_host": sum(c.isdigit() for c in host),
        "digit_ratio_url": sum(c.isdigit() for c in u) / max(len(u), 1),
        "num_subdomains": len([s for s in ext.subdomain.split(".") if s and s != "www"]),
        "num_path_segments": len([s for s in p.path.split("/") if s]),
        "num_params": len(p.query.split("&")) if p.query else 0,
        "num_special": sum(u.count(c) for c in "%~=&+"),
        "has_ip_host": int(bool(IP_RE.match(host))),
        "has_at": int("@" in p.netloc),
        "has_port": int(p.port is not None),
        "has_double_slash_path": int("//" in p.path),
        "is_https": int(p.scheme == "https"),
        "is_punycode": int("xn--" in host),
        "has_non_ascii": int(any(ord(c) > 127 for c in unquote(url))),
        "is_shortener": int(reg in config.SHORTENERS),
        "is_free_hosting": int(any(host == f or host.endswith("." + f) or (host + p.path).startswith(f)
                                   for f in config.FREE_HOSTING)),
        "suspicious_tld": int(ext.suffix.split(".")[-1] in config.SUSPICIOUS_TLDS),
        "num_suspicious_words": sum(w in low for w in config.SUSPICIOUS_WORDS),
        "brand_in_url": int(bool(brands_in_url)),
        "brand_in_subdomain_or_path": int(any(b in ext.subdomain or b in path_q for b in brands_in_url)),
        "brand_not_registered_domain": int(bool(brands_in_url) and not brand_in_domain),
        "domain_entropy": round(shannon(ext.domain), 4),
        "domain_len": len(ext.domain),
        "longest_token": max((len(t) for t in tokens), default=0),
        "num_tokens": len(tokens),
        "wp_path": int("/wp-content/" in low or "/wp-includes/" in low or "/wp-admin/" in low),
        "php_or_html_file": int(bool(re.search(r"\.(php|html?|aspx?)($|\?)", p.path.lower()))),
    }


FEATURE_NAMES = list(url_features("https://example.com").keys())


def features_frame(urls) -> pd.DataFrame:
    return pd.DataFrame([url_features(u) for u in urls], columns=FEATURE_NAMES)
