"""
Walmart product-page scraper.

Walmart embeds the top ~10 customer reviews (text, rating, title) inside the
page's __NEXT_DATA__ JSON, with no login required. Returns None on any
failure — callers must fall back gracefully.
"""
import json
import re

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

TIMEOUT = 8
_NEXT_DATA_RE = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)
_OG_TITLE_RE = re.compile(r'<meta property="og:title" content="([^"]+)"')


def fetch_walmart_reviews(item_id: str):
    """Fetch real reviews for a Walmart item id.

    Returns {'name': product title, 'reviews': [{'text', 'rating', 'title'}]}
    or None if unavailable/blocked.
    """
    try:
        r = requests.get(f"https://www.walmart.com/ip/{item_id}",
                         headers=HEADERS, timeout=TIMEOUT)
        if r.status_code != 200:
            return None
        low = r.text.lower()
        if "robot check" in low or "verify your identity" in low or "captcha" in low:
            return None

        m = _NEXT_DATA_RE.search(r.text)
        reviews = []
        if m:
            data = json.loads(m.group(1))
            raw = (data.get("props", {}).get("pageProps", {})
                   .get("initialData", {}).get("data", {})
                   .get("reviews", {}).get("customerReviews", []))
            for rv in raw:
                text = (rv.get("reviewText") or "").strip()
                if text:
                    reviews.append({
                        "text": text,
                        "rating": float(rv.get("rating") or 0),
                        "title": rv.get("reviewTitle") or "",
                    })
        if not reviews:
            return None

        name = None
        t = _OG_TITLE_RE.search(r.text)
        if t:
            name = re.sub(r"\s*[-|]\s*Walmart.*$", "", t.group(1)).strip()
        return {"name": name or f"Walmart Product {item_id}", "reviews": reviews}
    except Exception:
        return None
