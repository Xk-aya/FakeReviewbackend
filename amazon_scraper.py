"""
Lightweight Amazon product-page fetcher.

Amazon gates full review listings behind login/JS, so we only extract the
product title (server-rendered) for the simulated-analysis demo path.
Returns None on any failure — callers must fall back gracefully.
"""
import re

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

TIMEOUT = 6
_TITLE_RE = re.compile(r'id="productTitle"[^>]*>\s*(.*?)\s*</span>', re.S)


def fetch_product_title(asin: str):
    """Fetch the product title for an ASIN, or None if unavailable/blocked."""
    try:
        r = requests.get(f"https://www.amazon.com/dp/{asin}",
                         headers=HEADERS, timeout=TIMEOUT)
        if r.status_code != 200:
            return None
        if "Robot Check" in r.text or "captcha" in r.text.lower():
            return None
        m = _TITLE_RE.search(r.text)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()
    except Exception:
        pass
    return None
