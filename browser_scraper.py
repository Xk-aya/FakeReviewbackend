"""
Real-browser review scraper (Selenium + headless Edge).

Anti-bot systems gate review content behind JS rendering. A real browser
passes those checks, so we drive headless Edge to the product page, scroll to
trigger the lazy-loaded reviews section, and extract review text from the DOM.

Callers MUST cache the result: each product only needs to be scraped once,
which keeps demo-day runs instant and independent of network/bot checks.
"""
import re
import time

from selenium import webdriver
from selenium.webdriver.edge.options import Options
from selenium.common.exceptions import WebDriverException

CAPTCHA_PAT = re.compile(
    r"Robot Check|Type the characters|captcha|verify your identity|not a robot", re.I)

# Most-preferred-first, platform-informed review selectors
REVIEW_SELECTORS = [
    '[data-hook="review-body"]',            # Amazon
    '.review-text-content span',            # Amazon (older layouts)
    '[data-automation-id="review-text"]',   # Walmart
    '.ugc-review__body',                    # Best Buy-ish
    '[class*="review-text" i]',             # generic fallback
    '[class*="reviewText" i]',              # generic fallback
]
TITLE_SELECTORS = [
    '#productTitle',                        # Amazon
    '[data-automation-id="product-title"]', # Walmart
    'h1',
]


def _build_driver():
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--window-size=1280,2200")
    opts.add_argument("--lang=en-US")
    opts.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 "
        "Edg/120.0.0.0")
    return webdriver.Edge(options=opts)


def scrape_product_reviews(url: str, scrolls: int = 7, timeout: int = 50):
    """Return {'name': title, 'reviews': [{'text','rating','title'}]} or None.

    None means blocked/captcha/no reviews — callers must fall back.
    """
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.common.by import By

    driver = None
    try:
        driver = _build_driver()
        driver.set_page_load_timeout(timeout)
        driver.get(url)
        time.sleep(4)
        if CAPTCHA_PAT.search(driver.page_source or ""):
            return None

        # Scroll until review elements appear (Amazon renders them lazily and
        # inconsistently), up to ~35s total.
        appeared = False
        for i in range(14):
            driver.execute_script("window.scrollBy(0, 1200);")
            time.sleep(1.6)
            for sel in REVIEW_SELECTORS[:3]:
                if driver.find_elements("css selector", sel):
                    appeared = True
                    break
            if appeared and i >= 3:
                break
        if not appeared:
            return None

        seen, reviews = set(), []
        for sel in REVIEW_SELECTORS:
            for el in driver.find_elements("css selector", sel):
                try:
                    text = (el.text or "").strip()
                except Exception:
                    continue
                if len(text) > 20 and text not in seen:
                    seen.add(text)
                    reviews.append({"text": text, "rating": 0.0, "title": ""})
            if len(reviews) >= 5:
                break
        if not reviews:
            return None

        name = None
        for sel in TITLE_SELECTORS:
            try:
                els = driver.find_elements("css selector", sel)
                if els and els[0].text.strip():
                    name = els[0].text.strip()
                    break
            except Exception:
                continue
        if not name:
            name = re.sub(r"\s*[-|].*$", "", driver.title or "").strip() or None

        return {"name": name or "Product", "reviews": reviews[:20]}
    except WebDriverException:
        return None
    finally:
        if driver:
            try:
                driver.quit()
            except Exception:
                pass


if __name__ == "__main__":
    import json, sys
    url = sys.argv[1] if len(sys.argv) > 1 else "https://www.amazon.com/dp/B0BDHWDR12"
    t0 = time.time()
    r = scrape_product_reviews(url)
    if r:
        print(f"OK in {time.time()-t0:.0f}s: {r['name'][:70]} | {len(r['reviews'])} reviews")
        for rv in r["reviews"][:3]:
            print(" -", rv["text"][:90].replace("\n", " "))
    else:
        print(f"FAILED in {time.time()-t0:.0f}s (blocked/captcha/no reviews)")
