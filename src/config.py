from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "data" / "sample" / "urls.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
BUNDLE_PATH = MODELS_DIR / "url_bundle.joblib"
RANDOM_STATE = 42

# Most recent N days are kept aside as a "future" test set (temporal generalisation)
FUTURE_DAYS = 7

# Verdict bands on the ensemble probability
SUSPICIOUS_FACTOR = 0.5     # suspicious if p >= threshold * factor

# Your organisation's own domains are never blocked
ALLOWLIST = {"example-corp.com"}
# Known-good popular domains (in production: Tranco top-10k minus free-hosting/shortener domains)
TRUSTED_DOMAINS_FILE = ROOT / "data" / "sample" / "trusted_domains.txt"

SUSPICIOUS_WORDS = ["login", "signin", "verify", "secure", "account", "update", "bank", "password", "confirm",
                    "wallet", "kyc", "refund", "unlock", "billing", "support", "recovery", "reward", "alert", "auth"]
SUSPICIOUS_TLDS = {"xyz", "top", "online", "site", "info", "live", "click", "shop", "cc", "icu", "buzz", "monster",
                   "rest", "support", "tk", "ml", "ga", "cf", "gq", "zip", "mov"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy", "t.ly", "ow.ly", "buff.ly"}
FREE_HOSTING = {"web.app", "firebaseapp.com", "weebly.com", "wixsite.com", "github.io", "netlify.app", "vercel.app",
                "blogspot.com", "pages.dev", "glitch.me", "000webhostapp.com", "sites.google.com", "forms.gle",
                "storage.googleapis.com", "ipfs.io", "r2.dev", "workers.dev"}
BRANDS = ["paypal", "microsoft", "office365", "outlook", "apple", "icloud", "amazon", "netflix", "sbi", "hdfc",
          "icici", "paytm", "phonepe", "irctc", "indiapost", "incometax", "airtel", "jio", "whatsapp", "instagram",
          "facebook", "dhl", "fedex", "bluedart", "linkedin", "dropbox", "docusign", "google", "axis", "kotak"]
