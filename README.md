# ML Project 3 — Real-Time Phishing & Malicious URL Detection

Scores any URL in milliseconds and returns **safe / suspicious / phishing** with human-readable reasons — no WHOIS or
network lookups needed. Two complementary models are **stacked**: a character n-gram logistic regression (learns
patterns like `-secure-login`, `paypa1`, `.top/`) and an XGBoost model over 32 engineered lexical features. Ships with a
FastAPI service, a Streamlit app and a **Chrome extension** (Manifest V3) that warns users before a phishing page loads.

```mermaid
flowchart LR
    U[URL from browser / email / proxy] --> N[normalise + trusted-domain check]
    N --> C[char 3-5-gram TF-IDF + LogReg]
    N --> F[32 lexical features + XGBoost]
    C --> S[stacking meta-model]
    F --> S
    S --> V[safe / suspicious / phishing + SHAP reasons]
    V --> E[Chrome extension · API · Streamlit]
```

## Project structure

```
ml3_phishing_url_detection/
├── data/sample/
│   ├── urls.csv                 # 15k labelled URLs (synthetic phishing patterns + real popular domains)
│   └── trusted_domains.txt      # known-good domains (use Tranco top-10k in production)
├── notebooks/01_end_to_end_phishing_urls.ipynb
├── src/
│   ├── features.py              # normalisation, offline registered-domain parsing, 32 lexical features
│   ├── models.py                # char n-gram LR, feature XGBoost, GroupKFold stacking ensemble
│   ├── train.py                 # domain-grouped split + future-week test, metrics, error analysis
│   └── predict.py               # PhishingURLDetector: verdict bands, trusted list, shortener handling, reasons
├── api/main.py                  # /check-url, /check-urls (CORS enabled for the extension)
├── app/streamlit_app.py
├── browser_extension/           # Chrome MV3 extension (background.js + warning page)
├── scripts/make_sample_data.py
└── tests/test_pipeline.py       # 13 tests
```

## Quick start

```bash
cd ml3_phishing_url_detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                                     # ~15 s
python -m src.predict "http://paypal.com.verify-account.xyz/login" "https://www.wikipedia.org"
streamlit run app/streamlit_app.py
uvicorn api.main:app --port 8000
pytest -q
```

### Chrome extension

1. Start the API: `uvicorn api.main:app --port 8000`
2. Chrome → `chrome://extensions` → enable **Developer mode** → **Load unpacked** → select `browser_extension/`.
3. Open a URL such as `http://paypal.com.verify-account.xyz/login` → you get a warning page (the domain doesn't need
   to exist; the check happens before navigation). The extension fails open if the API is down.

## Using real data

| Source | What | How |
|---|---|---|
| PhiUSIIL Phishing URL Dataset (UCI, 2024) | ~235k labelled URLs | `python -m src.train --csv data/raw/PhiUSIIL_Phishing_URL_Dataset.csv --url-col URL --label-col label --phish-value 0` — in PhiUSIIL **label 1 = legitimate**, so phishing is `0` (verify in the dataset docs) |
| PhishTank / OpenPhish | fresh phishing URLs | build a recent “future” test set |
| Tranco list | popular benign domains | benign URLs + `trusted_domains.txt` (remove free-hosting/shortener domains) |
| ISCX-URL2016 | benign/phishing/malware/spam/defacement | multi-class extension |

If the CSV has a date column named `collected_on`, the most recent 7 days become the future test set automatically.

## Results on the bundled sample (synthetic — pipeline check only)

| Model | Test F1 (unseen domains) | Test FPR | Future-week F1 |
|---|---|---|---|
| Char n-gram LogReg | 0.937 | 4.8% | 0.981 |
| Lexical XGBoost | 0.922 | 3.1% | 0.975 |
| **Stacked ensemble** | **0.950** | 3.9% | **0.987** |

Error analysis (`reports/errors_test.csv`): most mistakes are **URL shorteners** (destination unknown) and legitimate
brand domains never seen in training. That's why the detector adds production safeguards: a trusted-domain list
(which never trusts free-hosting children such as `sites.google.com`), and shortened links are downgraded to
*suspicious* with a “expand safely and re-check” reason instead of being blocked.

## How it works

1. **Normalise** URLs and parse the registered domain with the public-suffix list (bundled snapshot, offline).
2. **Features** — lengths/counts, IP host, `@` trick, punycode/homoglyphs, shorteners, free hosting, abused TLDs,
   lure words, brand in subdomain/path but not in the registered domain, domain entropy, WordPress kit paths…
3. **Split by registered domain** (GroupShuffleSplit) — the same domain never appears in train and test.
4. **Stacking** — 5-fold GroupKFold out-of-fold probabilities of both models → logistic-regression meta-model;
   threshold = best out-of-fold F1; *suspicious* band = 0.5×threshold.
5. **Reasons** — XGBoost SHAP contributions mapped to plain-English explanations.

## Extensions

- WHOIS/RDAP domain age, certificate age, DNS records (cache aggressively — servers rate-limit).
- Visual similarity: screenshot + Siamese CNN vs. brand login pages; QR-code (“quishing”) decoding.
- Brand protection: generate look-alikes of your company domain with `dnstwist` and monitor registrations.

## Resume bullet

> Developed a real-time phishing URL detector (char n-gram LogReg + XGBoost stacking) reaching [X] F1 on a
> domain-grouped test set and [Y] F1 on next-week phishing feeds; shipped as a FastAPI service, Streamlit app and a
> Chrome extension that explains every warning.
