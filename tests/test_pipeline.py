from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src import config
from src.features import FEATURE_NAMES, normalise, registered_domain, url_features

ROOT = Path(__file__).resolve().parents[1]


def test_normalise():
    assert normalise("Example.COM/path/") == "http://example.com/path"
    assert normalise("https://a.com:443/") == "https://a.com"
    assert normalise("http://a.com:8080/x?y=1") == "http://a.com:8080/x?y=1"


def test_registered_domain_offline():
    assert registered_domain("https://login.microsoftonline.com/x") == "microsoftonline.com"
    assert registered_domain("http://a.b.example.co.uk/") == "example.co.uk"
    assert registered_domain("http://10.0.0.1/a") == "10.0.0.1"


@pytest.mark.parametrize("url,feature,value", [
    ("http://192.168.1.10/login.php", "has_ip_host", 1),
    ("http://www.paypal.com@evil.xyz/", "has_at", 1),
    ("https://xn--pypal-4ve.com/", "is_punycode", 1),
    ("https://bit.ly/abc", "is_shortener", 1),
    ("https://abc.web.app/", "is_free_hosting", 1),
    ("https://sbi-kyc.xyz/", "suspicious_tld", 1),
    ("https://paypal.com.verify.top/", "brand_not_registered_domain", 1),
    ("https://www.paypal.com/signin", "brand_not_registered_domain", 0),
])
def test_url_features(url, feature, value):
    f = url_features(url)
    assert list(f) == FEATURE_NAMES
    assert f[feature] == value


@pytest.fixture(scope="module")
def detector(tmp_path_factory):
    from src.predict import PhishingURLDetector
    from src.train import run
    p = tmp_path_factory.mktemp("m") / "b.joblib"
    metrics = run(out_bundle=p)
    return PhishingURLDetector(p), metrics


def test_training_metrics(detector):
    _, m = detector
    assert m["test"]["ensemble"]["f1"] > 0.85
    assert m["test"]["ensemble"]["pr_auc"] > 0.9


def test_verdicts(detector):
    det, _ = detector
    assert det.check("http://paypal.com.verify-account.xyz/login")["verdict"] == "phishing"
    assert det.check("https://www.wikipedia.org/wiki/Phishing")["verdict"] == "safe"
    assert det.check("https://bit.ly/3xYz9Ab")["verdict"] in {"suspicious", "safe"}   # never auto-block shorteners
    # trusted parent domain (google.com) must not whitelist free-hosting children (sites.google.com)
    assert det.check("https://sites.google.com/view/sbi-kyc-update")["verdict"] != "safe"


def test_api_and_app():
    if not config.BUNDLE_PATH.exists():
        from src.train import run
        run()
    from api.main import app
    c = TestClient(app)
    r = c.post("/check-url", json={"url": "http://185.22.11.9/hdfc/login.php"})
    assert r.status_code == 200 and r.json()["verdict"] == "phishing"
    assert len(c.post("/check-urls", json={"urls": ["https://github.com", "https://x.xyz"]}).json()) == 2
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180)
    at.run()
    assert not at.exception
