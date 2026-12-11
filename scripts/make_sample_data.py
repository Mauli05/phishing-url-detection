"""Generate a synthetic, labelled URL dataset for testing the phishing-URL pipeline.

Benign URLs use real popular domains with realistic paths (including legitimate
login pages and long tracking URLs). Phishing URLs follow techniques seen in real
campaigns: combosquatting (brand + keyword), subdomain abuse, typosquatting,
IP-address hosts, punycode homoglyphs, '@' tricks, free-hosting / site-builder
pages, compromised-WordPress paths and URL shorteners. A `collected_on` date
lets you hold out the most recent week as a "future" test set.

All phishing URLs are GENERATED strings (none were taken from live feeds).
For real data see README (PhiUSIIL, PhishTank, OpenPhish, Tranco).

    python scripts/make_sample_data.py --benign 9000 --phish 7000
"""
from __future__ import annotations

import argparse
import random
import string
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

R = random.Random(11)

BENIGN_DOMAINS = [
    "google.com", "youtube.com", "facebook.com", "wikipedia.org", "amazon.com", "amazon.in", "instagram.com",
    "linkedin.com", "microsoft.com", "apple.com", "github.com", "stackoverflow.com", "reddit.com", "netflix.com",
    "office.com", "live.com", "outlook.com", "yahoo.com", "bing.com", "twitter.com", "x.com", "whatsapp.com",
    "zoom.us", "dropbox.com", "adobe.com", "salesforce.com", "paypal.com", "ebay.com", "spotify.com", "medium.com",
    "nytimes.com", "bbc.co.uk", "theguardian.com", "cnn.com", "reuters.com", "bloomberg.com", "forbes.com",
    "flipkart.com", "myntra.com", "swiggy.com", "zomato.com", "paytm.com", "phonepe.com", "irctc.co.in",
    "onlinesbi.sbi", "sbi.co.in", "hdfcbank.com", "icicibank.com", "axisbank.com", "kotak.com", "incometax.gov.in",
    "uidai.gov.in", "india.gov.in", "digilocker.gov.in", "indiapost.gov.in", "airtel.in", "jio.com", "naukri.com",
    "timesofindia.indiatimes.com", "ndtv.com", "thehindu.com", "hindustantimes.com", "moneycontrol.com",
    "zerodha.com", "groww.in", "makemytrip.com", "bookmyshow.com", "olacabs.com", "uber.com", "coursera.org",
    "udemy.com", "edx.org", "khanacademy.org", "python.org", "pypi.org", "docs.python.org", "kaggle.com",
    "huggingface.co", "arxiv.org", "nature.com", "sciencedirect.com", "ieee.org", "acm.org", "mozilla.org",
    "w3schools.com", "geeksforgeeks.org", "atlassian.com", "slack.com", "notion.so", "canva.com", "figma.com",
    "cloudflare.com", "digitalocean.com", "aws.amazon.com", "azure.microsoft.com", "cloud.google.com",
    "mitre.org", "attack.mitre.org", "nvd.nist.gov", "cisa.gov", "cert-in.org.in", "owasp.org", "virustotal.com",
    "shodan.io", "kali.org", "splunk.com", "elastic.co", "crowdstrike.com", "paloaltonetworks.com",
    "fortinet.com", "zscaler.com", "dhl.com", "fedex.com", "bluedart.com", "dtdc.in", "booking.com",
    "tripadvisor.com", "airbnb.com", "imdb.com", "hotstar.com", "primevideo.com", "sonyliv.com",
]
LOGIN_PATHS = ["/login", "/signin", "/account/login", "/auth/login?next=/dashboard", "/netbanking/", "/myaccount",
               "/accounts/ServiceLogin?service=mail", "/sso/login", "/user/login?redirect=%2Fhome"]
WORDS = ["news", "products", "blog", "help", "support", "docs", "search", "careers", "about", "pricing", "events",
         "download", "articles", "category", "shop", "deals", "offers", "investor-relations", "contact", "faq",
         "results", "watch", "profile", "settings", "orders", "cart", "track", "tutorial", "guide", "release-notes"]
BRANDS = {"paypal": "paypal.com", "microsoft": "microsoft.com", "office365": "office.com", "outlook": "outlook.com",
          "apple": "apple.com", "icloud": "apple.com", "amazon": "amazon.in", "netflix": "netflix.com",
          "sbi": "onlinesbi.sbi", "hdfc": "hdfcbank.com", "icici": "icicibank.com", "paytm": "paytm.com",
          "phonepe": "phonepe.com", "irctc": "irctc.co.in", "indiapost": "indiapost.gov.in",
          "incometax": "incometax.gov.in", "airtel": "airtel.in", "jio": "jio.com", "whatsapp": "whatsapp.com",
          "instagram": "instagram.com", "facebook": "facebook.com", "dhl": "dhl.com", "fedex": "fedex.com",
          "bluedart": "bluedart.com", "linkedin": "linkedin.com", "dropbox": "dropbox.com", "docusign": "docusign.com"}
LURE = ["login", "secure", "verify", "update", "account", "kyc", "support", "billing", "confirm", "unlock",
        "refund", "reward", "alert", "auth", "wallet", "recovery", "payment", "delivery", "tracking", "service"]
BAD_TLDS = ["xyz", "top", "online", "site", "info", "live", "click", "shop", "cc", "icu", "buzz", "monster",
            "rest", "support", "com", "in", "net", "org", "co"]
FREE_HOSTS = ["{r}.web.app", "{r}.firebaseapp.com", "{r}.weebly.com", "{r}.wixsite.com/{b}", "sites.google.com/view/{b}-{l}",
              "{r}.github.io/{b}", "{r}.netlify.app", "{r}.vercel.app", "forms.gle/{R}", "{r}.blogspot.com",
              "storage.googleapis.com/{r}/{b}.html", "{r}.pages.dev", "ipfs.io/ipfs/Qm{R}"]
SHORTENERS = ["bit.ly", "tinyurl.com", "cutt.ly", "is.gd", "rb.gy", "t.ly"]
HOMOGLYPH = {"a": "а", "o": "о", "e": "е", "p": "р", "c": "с", "i": "і"}  # Cyrillic look-alikes


def rnd(k=8, alpha=string.ascii_lowercase + string.digits):
    return "".join(R.choice(alpha) for _ in range(k))


def benign_url() -> tuple[str, str]:
    d = R.choice(BENIGN_DOMAINS)
    host = d if d.count(".") >= 2 or R.random() < 0.3 else "www." + d
    r = R.random()
    if r < 0.15:
        path = R.choice(LOGIN_PATHS)
    elif r < 0.30:
        path = f"/search?q={'+'.join(R.sample(WORDS, 2))}&hl=en&src={rnd(4)}"
    elif r < 0.40:  # long marketing / tracking URL
        path = (f"/{R.choice(WORDS)}/{rnd(6)}?utm_source={R.choice(['newsletter', 'twitter', 'google'])}"
                f"&utm_medium=email&utm_campaign={rnd(10)}&ref={rnd(16)}")
    elif r < 0.55:
        path = f"/{R.choice(WORDS)}/{R.randint(2015, 2026)}/{R.randint(1, 12):02d}/{'-'.join(R.sample(WORDS, 3))}"
    elif r < 0.62:
        path = ""
    else:
        path = "/" + "/".join(R.sample(WORDS, R.randint(1, 3)))
        if R.random() < 0.3:
            path += f"/{R.randint(100, 999999)}"
    scheme = "https" if R.random() < 0.97 else "http"
    if R.random() < 0.02:  # benign shortened links exist too
        return f"https://{R.choice(SHORTENERS)}/{rnd(7, string.ascii_letters + string.digits)}", "shortener"
    return f"{scheme}://{host}{path}", d


def typo(word: str) -> str:
    ops = [lambda w: w.replace("o", "0", 1), lambda w: w.replace("l", "1", 1), lambda w: w.replace("i", "1", 1),
           lambda w: w.replace("m", "rn", 1), lambda w: w[:-1] + w[-1] * 2,
           lambda w: w[: len(w) // 2] + w[len(w) // 2 + 1:], lambda w: w + R.choice(["-in", "s", "app", "24"])]
    out = R.choice(ops)(word)
    return out if out != word else word + "s"


def phishing_url() -> tuple[str, str]:
    b, real = R.choice(list(BRANDS.items()))
    lure = R.choice(LURE)
    tld = R.choice(BAD_TLDS)
    path = R.choice(["/", f"/{lure}", f"/{lure}.php", f"/{b}/{lure}/index.html", f"/{rnd(6)}/{lure}?id={rnd(12)}",
                     f"/secure/{rnd(10)}/", f"/{lure}?session={rnd(24)}&email=user%40mail.com"])
    t = R.random()
    if t < 0.20:      # combosquatting
        dom = f"{b}-{lure}{R.choice(['', '-' + R.choice(LURE)])}.{tld}"
        url = f"{R.choice(['https', 'http'])}://{R.choice(['', 'www.'])}{dom}{path}"
    elif t < 0.33:    # subdomain abuse
        dom = f"{rnd(R.randint(5, 9))}.{tld}"
        url = f"http{'s' if R.random() < 0.6 else ''}://{real.split('.')[0]}.com.{lure}.{dom}{path}"
    elif t < 0.46:    # typosquatting
        name, suffix = real.split(".", 1)
        dom = f"{typo(name)}.{suffix if R.random() < 0.5 else tld}"
        url = f"https://{R.choice(['', 'www.', 'secure.', 'login.'])}{dom}{path}"
    elif t < 0.54:    # raw IP host
        dom = ".".join(str(R.randint(1, 254)) for _ in range(4))
        url = f"http://{dom}{R.choice(['', ':8080'])}/{b}/{lure}.php"
    elif t < 0.60:    # punycode / homoglyph
        name = real.split(".")[0]
        glyph = "".join(HOMOGLYPH.get(ch, ch) if R.random() < 0.4 else ch for ch in name)
        dom = ("xn--" + rnd(len(name)) + "-" + rnd(3)) if glyph == name else glyph
        dom = dom.encode("idna").decode() if not dom.startswith("xn--") else dom
        url = f"https://{dom}.com{path}"
    elif t < 0.65:    # '@' trick: everything before @ is ignored by the browser
        dom = f"{rnd(7)}.{tld}"
        url = f"http://www.{real}@{dom}{path}"
    elif t < 0.83:    # free hosting / site builders (hard: trusted parent domain)
        tpl = R.choice(FREE_HOSTS)
        host = tpl.format(r=f"{b}-{lure}-{rnd(4)}" if R.random() < 0.6 else rnd(10), b=b, l=lure,
                          R=rnd(10, string.ascii_letters + string.digits))
        dom = host.split("/")[0]
        url = f"https://{host}{'' if '/' in host else R.choice(['', '/', '/index.html', f'/{lure}'])}"
    elif t < 0.93:    # compromised legitimate-looking site (hard)
        dom = f"{R.choice(WORDS)}{R.choice(['-', ''])}{rnd(R.randint(4, 7), string.ascii_lowercase)}.{R.choice(['com', 'in', 'org', 'net', 'co.in'])}"
        url = f"https://{dom}/wp-content/{R.choice(['plugins', 'uploads', 'themes'])}/{rnd(6)}/{b}/{lure}/"
    else:             # shortener hiding the destination
        dom = R.choice(SHORTENERS)
        url = f"https://{dom}/{rnd(7, string.ascii_letters + string.digits)}"
    return url, dom


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benign", type=int, default=9000)
    ap.add_argument("--phish", type=int, default=7000)
    ap.add_argument("--out", default="data/sample/urls.csv")
    args = ap.parse_args()
    start = date(2025, 9, 1)
    rows = [(*benign_url(), 0) for _ in range(args.benign)] + [(*phishing_url(), 1) for _ in range(args.phish)]
    df = pd.DataFrame(rows, columns=["url", "source_domain", "label"]).drop_duplicates("url")
    df["collected_on"] = [start + timedelta(days=R.randint(0, 60)) for _ in range(len(df))]
    df = df.sample(frac=1, random_state=3).reset_index(drop=True)[["url", "label", "collected_on"]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(df)} urls ({df.label.mean():.1%} phishing)")


if __name__ == "__main__":
    main()
