"""
FastAPI backend — Fake Review Detection System (Demo 2)
Features: single prediction, batch, URL analysis, evaluation dashboard
"""
import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from predict import predict_single, predict_batch, get_evaluation, get_reason_tags
from pymongo import MongoClient
from bson import ObjectId
import re
import json
from urllib.parse import urlparse
from amazon_scraper import fetch_product_title
from walmart_scraper import fetch_walmart_reviews

# ============================================================================
# MONGODB CONNECTION (optional — browser data falls back to browser_data.json)
# ============================================================================
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("DB_NAME", "fake_review_db")

mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
db = mongo_client[DB_NAME]


def mongo_available() -> bool:
    """True if MongoDB is reachable within the short selection timeout."""
    try:
        mongo_client.admin.command("ping")
        return True
    except Exception:
        return False

app = FastAPI(title="Fake Review Detector API v2", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SingleReviewRequest(BaseModel):
    text: str
    rating: Optional[float] = None
    category: Optional[str] = None
    use_ensemble: bool = True


class BatchRequest(BaseModel):
    reviews: List[str]
    use_ensemble: bool = True


class URLRequest(BaseModel):
    url: str


class ImportRequest(BaseModel):
    reviews: List[str]
    product_name: Optional[str] = None
    url: Optional[str] = None


# === MOCK PRODUCT DATABASE ===
# Simulates scraped reviews for demo URLs
MOCK_PRODUCTS = {
    "B08N5WRWNW": {
        "name": "Wireless Bluetooth Earbuds Pro",
        "category": "Electronics_5",
        "reviews": [
            "Absolutely amazing sound quality!!! Best earbuds I've ever owned. Must buy!",
            "Battery lasts all day. Comfortable fit, great for workouts.",
            "Great product, good quality, fast delivery. Very satisfied.",
            "Changed my life!!! Best purchase ever. Highly recommend to everyone!!!",
            "Sound is decent but bass could be stronger. Overall good value.",
            "Best earbuds ever!!! Amazing quality, must buy now!!!",
            "Good product ok, works fine, satisfied with purchase",
            "Terrible, stopped working after one week. Waste of money.",
            "Love the noise cancellation. Perfect for commuting.",
            "Amazing product!!! Best ever!!! Must buy!!! Changed my life!!!",
        ]
    },
    "B09G9FPHY6": {
        "name": "Organic Dog Treats (Pack of 3)",
        "category": "Pet_Supplies_5",
        "reviews": [
            "My dog loves these!!! Best treats ever. Must buy for all dog owners!!!",
            "Good quality ingredients. Dog seems to enjoy them.",
            "Package arrived quickly. Treats look fresh and smell good.",
            "Amazing!!! Changed my dog's life!!! Best purchase ever!!!",
            "My dog wouldn't eat them. Disappointed with this brand.",
            "Great product, good quality, fast delivery, very satisfied",
            "Best treats!!! Must buy!!! Amazing quality!!!",
            "Dog loves them. Will definitely reorder.",
        ]
    }
}


# ============================================================================
# PRODUCT DATABASE (from browser_data.json)
# ============================================================================
BROWSER_DATA_PATH = Path(__file__).parent / "model" / "browser_data.json"
_browser_db = None

def get_browser_db():
    global _browser_db
    if _browser_db is None:
        if BROWSER_DATA_PATH.exists():
            with open(BROWSER_DATA_PATH, 'r', encoding='utf-8') as f:
                _browser_db = json.load(f)
        else:
            _browser_db = {"tree": [], "products": {}}
    return _browser_db


@app.get("/")
def root():
    return {"status": "Fake Review Detector API v2 running", "features": ["predict", "batch", "url", "browser", "evaluate"]}


@app.post("/predict")
def predict(req: SingleReviewRequest):
    """Single review prediction with signal breakdown and reason tags."""
    result = predict_single(req.text, req.rating, req.category, req.use_ensemble)
    result["reasons"] = get_reason_tags(req.text)
    result["text"] = req.text[:200]
    return result


@app.post("/predict_batch")
def batch_predict(req: BatchRequest):
    """Batch prediction with flagged review list."""
    results = predict_batch(req.reviews, req.use_ensemble)
    flagged = []
    for i, r in enumerate(results):
        if r["label"] == "fake":
            flagged.append({
                "index": i,
                "text": req.reviews[i][:120],
                **r,
                "reasons": get_reason_tags(req.reviews[i])[:3]
            })
    return {
        "total": len(req.reviews),
        "flagged_count": len(flagged),
        "flagged": flagged,
        "all_results": results,
    }


def parse_product_url(url: str):
    """Detect platform and extract the product id from a messy browser URL.

    Strips query strings/fragments and handles platform-specific path formats:
      amazon.com*/dp/ASIN, /gp/product/ASIN
      walmart.com/ip/<slug>/<itemId> or /ip/<itemId>
    Returns (platform, product_id) or (None, None).
    """
    cleaned = url.strip().split('?')[0].split('？')[0].split('#')[0].rstrip('/')
    if '://' not in cleaned:
        cleaned = 'https://' + cleaned
    parsed = urlparse(cleaned)
    host = parsed.netloc.lower()
    path = parsed.path

    if 'amazon.' in host:
        m = re.search(r'/(?:dp|gp/product)/([A-Z0-9]{10})', path)
        if not m:
            m = re.search(r'/([A-Z0-9]{10})(?:/|$)', path)
        if m:
            return 'amazon', m.group(1)
    elif 'walmart.com' in host:
        m = re.search(r'/ip/(?:[^/]+/)?(\d{6,13})$', path)
        if m:
            return 'walmart', m.group(1)
    return None, None


@app.post("/analyze_url")
def analyze_url(req: URLRequest):
    """
    Parse product URL and analyze its reviews.
    - Walmart link        -> LIVE analysis of real reviews (cached)
    - Known demo ASINs    -> curated offline demo products
    - Other Amazon links  -> simulated analysis (real model, simulated reviews)
    - Unparseable URL     -> small demo payload
    """
    url = req.url.strip()
    platform, pid = parse_product_url(url)

    demo_flagged = [
        {"index": 0, "text": "Absolutely amazing!!! Best ever!!! Must buy!!!", "label": "fake", "confidence": 0.87, "proba_fake": 0.87, "reasons": ["Excessive exclamation marks", "Exaggerated sentiment"]},
        {"index": 3, "text": "Changed my life!!! Must buy!!!", "label": "fake", "confidence": 0.91, "proba_fake": 0.91, "reasons": ["Exaggerated sentiment", "Template/recommend phrase"]},
    ]

    if platform == 'amazon' and pid in MOCK_PRODUCTS:
        product = MOCK_PRODUCTS[pid]
        reviews = product["reviews"]
        results = predict_batch(reviews, use_ensemble=True)

        all_results = []
        for i, r in enumerate(results):
            all_results.append({
                "index": i,
                "text": reviews[i],
                "label": r["label"],
                "confidence": r["confidence"],
                "proba_fake": r["proba_fake"],
                "reasons": get_reason_tags(reviews[i])[:3],
            })

        flagged = [r for r in all_results if r["label"] == "fake"]
        top_suspicious = sorted(flagged, key=lambda r: r["proba_fake"], reverse=True)[:3]

        return {
            "status": "success",
            "source": "demo_curated",
            "asin": pid,
            "product_name": product["name"],
            "category": product["category"],
            "total_reviews": len(reviews),
            "flagged_count": len(flagged),
            "suspicious_pct": round(len(flagged) / len(reviews) * 100, 1),
            "top_suspicious": top_suspicious,
            "all_results": all_results,
        }
    elif platform == 'walmart':
        live = get_walmart_analysis(pid)
        if live:
            return live
        simulated = get_simulated_analysis(pid, name_fallback=f"Walmart Product {pid}", fetch_title=False)
        if simulated:
            simulated["message"] = (
                "Walmart is temporarily rate-limiting automated access, so this "
                "analysis uses simulated reviews from the matching product category "
                "in our labelled dataset — the detection pipeline (multi-signal "
                "ensemble) is the real production model."
            )
            return simulated
        return {
            "status": "demo_mode",
            "message": "Walmart link parsed but temporarily unavailable. Showing sample analysis.",
            "asin": pid,
            "product_name": "Demo Product",
            "total_reviews": 5,
            "flagged_count": 2,
            "suspicious_pct": 40.0,
            "top_suspicious": demo_flagged,
            "flagged": demo_flagged,
        }
    elif platform == 'amazon':
        simulated = get_simulated_analysis(pid)
        if simulated:
            return simulated
        # fall through to demo payload if no browser data is available
        return {
            "status": "demo_mode",
            "message": "ASIN parsed but no analysis data available. Showing sample analysis.",
            "asin": pid,
            "product_name": "Demo Product",
            "total_reviews": 5,
            "flagged_count": 2,
            "suspicious_pct": 40.0,
            "top_suspicious": demo_flagged,
            "flagged": demo_flagged,
        }
    else:
        # Return demo with default product
        return {
            "status": "demo_mode",
            "message": "Could not parse a product link (supports Amazon and Walmart URLs). Showing sample analysis.",
            "asin": "DEMO",
            "product_name": "Demo Product",
            "total_reviews": 5,
            "flagged_count": 2,
            "suspicious_pct": 40.0,
            "top_suspicious": demo_flagged,
            "flagged": demo_flagged,
        }


SIMULATED_NOTICE = (
    "Amazon restricts automated access to review content, so this analysis uses "
    "simulated product reviews from our labelled dataset — the detection pipeline "
    "(multi-signal ensemble) is the real production model."
)


@app.post("/analyze_imported")
def analyze_imported(req: ImportRequest):
    """Analyze user-imported review texts (manual paste or browser bookmarklet).

    Works for ANY platform: the user copies reviews from a product page they
    opened themselves, which bypasses every anti-bot restriction.
    """
    texts = [t.strip() for t in req.reviews if t and t.strip()]
    if not texts:
        return {"error": "No reviews provided"}, 400
    texts = texts[:100]

    preds = predict_batch(texts)
    all_results = []
    for i, (t, p) in enumerate(zip(texts, preds)):
        all_results.append({
            "index": i,
            "text": t,
            "label": p["label"],
            "confidence": p["confidence"],
            "proba_fake": p["proba_fake"],
            "reasons": get_reason_tags(t)[:3],
        })
    flagged = [r for r in all_results if r["label"] == "fake"]
    top_suspicious = sorted(flagged, key=lambda r: r["proba_fake"], reverse=True)[:3]
    total = len(all_results)

    platform, pid = (None, None)
    if req.url:
        platform, pid = parse_product_url(req.url)

    result = {
        "status": "success",
        "source": "imported",
        "asin": pid or "IMPORTED",
        "product_name": req.product_name or f"Imported product ({total} reviews)",
        "category": f"Imported from {platform}" if platform else "Imported",
        "total_reviews": total,
        "flagged_count": len(flagged),
        "suspicious_pct": round(len(flagged) / total * 100, 1) if total else 0.0,
        "top_suspicious": top_suspicious,
        "all_results": all_results,
    }

    # Cache imported analyses keyed by product id, so re-pasting the same
    # product link later returns this live analysis instead of simulated data.
    if platform and pid and mongo_available():
        try:
            cached_doc = dict(result)
            cached_doc["source"] = "live_cached"
            cached_doc["platform"] = platform
            cached_doc["asin"] = pid
            cached_doc["message"] = (
                "Analysis of real reviews imported from the live product page "
                "(cached locally — no live fetch needed)."
            )
            db.url_analyses.delete_many({"asin": pid})
            db.url_analyses.insert_one(cached_doc)
        except Exception:
            pass

    return result


# Keyword map from product-title words to browser_data.json subcategory id
# prefixes, so simulated reviews are drawn from a matching product category.
CATEGORY_KEYWORDS = [
    ("electronics_accessories", "Electronics", [
        "earbud", "headphone", "earphone", "iphone", "phone", "charger", "charging",
        "adapter", "cable", "laptop", "bluetooth", "speaker", "tablet", "camera",
        "airpods", "usb", "power bank", "smartwatch", "keyboard", "mouse", "monitor",
        "tv", "console", "gaming", "router", "battery",
    ]),
    ("home_kitchen", "Home & Living", [
        "air fryer", "fryer", "oven", "kitchen", "cookware", "blender", "coffee maker",
        "espresso", "vacuum", "lamp", "pillow", "mattress", "towel", "knife", "pot",
        "pan", "mixer", "toaster", "kettle", "mug", "organizer", "bedding", "sheet",
        "chair", "desk", "sofa",
    ]),
    ("beauty_skincare", "Beauty & Personal Care", [
        "cream", "serum", "shampoo", "moisturizer", "cleanser", "lotion", "makeup",
        "lipstick", "skincare", "conditioner", "sunscreen", "toner", "mascara",
        "foundation", "fragrance", "perfume", "deodorant",
    ]),
    ("clothing_accessories", "Fashion", [
        "shirt", "shoes", "dress", "jacket", "jeans", "socks", "hat", "backpack",
        "wallet", "belt", "sneaker", "boots", "hoodie", "leggings", "sunglasses",
        "coat", "sweater",
    ]),
    ("food_beverage", "Food & Beverages", [
        "snack", "coffee", "tea", "chocolate", "protein", "cookies", "candy", "chips",
        "sauce", "spice", "cereal", "juice", "vitamin", "supplement", "nuts", "honey",
    ]),
]

# Real titles for demo links whose pages cannot be fetched from the server.
KNOWN_PRODUCT_TITLES = {
    "17809361644": "Apple 40W Dynamic Power Adapter with 60W Max Fast Charging for iPhone 17",
    "17277565249": "T21 Wireless Earbuds Bluetooth 5.4 Headphones with Touch Screen, ANC/ENC Noise Cancelling",
    "17676671667": "Breezio Open Ear Earbuds, Bluetooth 5.4 Wireless Earbuds with Earhooks, 70H Playtime",
}


def infer_category(title):
    """Return (subcategory_id_prefix, display_name) best matching a title."""
    t = (title or "").lower()
    best, best_hits = None, 0
    for prefix, display, keywords in CATEGORY_KEYWORDS:
        hits = sum(1 for k in keywords if k in t)
        if hits > best_hits:
            best, best_hits = (prefix, display), hits
    return best if best else (None, None)


def get_simulated_analysis(asin: str, name_fallback: str = None, fetch_title: bool = True):
    """Simulated product analysis for any valid product id.

    Deterministically picks a product from the browser database (real dataset
    reviews with real model predictions), attaches the true Amazon product
    title when reachable, and caches the result per id.
    """
    if mongo_available():
        cached = db.url_analyses.find_one({"asin": asin, "source": "live_cached"}, {"_id": 0})
        if not cached:
            cached = db.url_analyses.find_one({"asin": asin}, {"_id": 0})
        if cached:
            if cached.get("source") != "live_cached":
                cached["message"] = SIMULATED_NOTICE
            return cached

    import random
    rng = random.Random(asin)
    browser_db = get_browser_db()
    products = list(browser_db.get("products", {}).values())
    if not products:
        return None

    if fetch_title:
        product_name = (
            fetch_product_title(asin)
            or KNOWN_PRODUCT_TITLES.get(asin)
            or name_fallback
            or f"Amazon Product {asin}"
        )
    else:
        product_name = KNOWN_PRODUCT_TITLES.get(asin) or name_fallback or f"Product {asin}"

    # Draw simulated reviews from the product category matching the title,
    # so e.g. an iPhone charger never gets children's-book reviews.
    cat_prefix, cat_display = infer_category(product_name)
    pool = products
    if cat_prefix:
        matched = [p for p in products if str(p.get("id", "")).startswith(cat_prefix)]
        if matched:
            pool = matched
    pick = rng.choice(pool)

    reviews = [
        {
            "index": i,
            "text": r.get("text", ""),
            "label": r.get("prediction", {}).get("label", "genuine"),
            "confidence": r.get("prediction", {}).get("confidence", 0.5),
            "proba_fake": r.get("prediction", {}).get("proba_fake", 0.5),
            "reasons": r.get("reasons", [])[:3],
        }
        for i, r in enumerate(pick.get("reviews", []))
    ]
    flagged = [r for r in reviews if r["label"] == "fake"]
    top_suspicious = sorted(flagged, key=lambda r: r["proba_fake"], reverse=True)[:3]
    total = len(reviews)

    result = {
        "status": "success",
        "source": "simulated",
        "asin": asin,
        "product_name": product_name,
        "category": cat_display or "Simulated demo data",
        "total_reviews": total,
        "flagged_count": len(flagged),
        "suspicious_pct": round(len(flagged) / total * 100, 1) if total else 0.0,
        "top_suspicious": top_suspicious,
        "all_results": reviews,
    }

    if mongo_available():
        try:
            db.url_analyses.insert_one(dict(result))
        except Exception:
            pass

    result["message"] = SIMULATED_NOTICE
    return result


def get_walmart_analysis(item_id: str):
    """LIVE analysis of real Walmart reviews for an item id (cached)."""
    if mongo_available():
        cached = db.url_analyses.find_one({"platform": "walmart", "asin": item_id}, {"_id": 0})
        if cached:
            return cached

    data = fetch_walmart_reviews(item_id)
    if not data:
        return None

    texts = [r["text"] for r in data["reviews"]]
    preds = predict_batch(texts)
    all_results = []
    for i, (r, p) in enumerate(zip(data["reviews"], preds)):
        all_results.append({
            "index": i,
            "text": r["text"],
            "label": p["label"],
            "confidence": p["confidence"],
            "proba_fake": p["proba_fake"],
            "reasons": get_reason_tags(r["text"])[:3],
        })
    flagged = [r for r in all_results if r["label"] == "fake"]
    top_suspicious = sorted(flagged, key=lambda r: r["proba_fake"], reverse=True)[:3]
    total = len(all_results)

    result = {
        "status": "success",
        "source": "live_walmart",
        "platform": "walmart",
        "asin": item_id,
        "product_name": data["name"],
        "category": "Walmart",
        "total_reviews": total,
        "flagged_count": len(flagged),
        "suspicious_pct": round(len(flagged) / total * 100, 1) if total else 0.0,
        "top_suspicious": top_suspicious,
        "all_results": all_results,
    }

    if mongo_available():
        try:
            db.url_analyses.insert_one(dict(result))
        except Exception:
            pass
    return result


@app.get("/evaluate")
def evaluate():
    """Return classifier performance evaluation."""
    results = get_evaluation()
    return {
        "evaluation_results": results,
        "note": (
            "Within-dataset: 20% hold-out of Amazon (40,432 reviews). "
            "Cross-dataset: train on one domain, test on the other (normalized text). "
            "Combined: trained on 80% of Amazon + Yelp, tested on each domain's hold-out. "
            "Ensemble fuses TF-IDF + Linguistic + Character features via a meta-classifier."
        ),
    }
# ============================================================================
# PRODUCT BROWSER ENDPOINTS
# Serve from MongoDB when available, otherwise fall back to browser_data.json
# ============================================================================
@app.get("/browser/categories")
def browser_categories():
    """Return 3-level category tree."""
    if mongo_available():
        categories = list(db.categories.find({}, {"_id": 0}))
        return {"categories": categories}

    tree = get_browser_db().get("tree", [])
    categories = [
        {
            "id": cat["id"],
            "name": cat["name"],
            "subcategories": [
                {"id": sub["id"], "name": sub["name"]}
                for sub in cat.get("subcategories", [])
            ],
        }
        for cat in tree
    ]
    return {"categories": categories}


@app.get("/browser/products")
def browser_products(subcategory: str):
    """Return product list for a given subcategory."""
    if mongo_available():
        products = list(db.products.find(
            {"subcategory_id": subcategory},
            {"_id": 0, "id": 1, "name": 1, "asin": 1, "stats": 1}
        ))
        return {"subcategory": subcategory, "products": products}

    browser_db = get_browser_db()
    product_ids = []
    for cat in browser_db.get("tree", []):
        for sub in cat.get("subcategories", []):
            if sub["id"] == subcategory:
                product_ids = sub.get("product_ids", [])

    products = browser_db.get("products", {})
    return {
        "subcategory": subcategory,
        "products": [
            {k: products[pid][k] for k in ("id", "name", "asin", "stats") if k in products[pid]}
            for pid in product_ids
            if pid in products
        ],
    }


@app.get("/browser/product/{product_id}")
def browser_product(product_id: str):
    """Return full product with reviews."""
    if mongo_available():
        prod = db.products.find_one({"id": product_id}, {"_id": 0})
        if not prod:
            return {"error": "Product not found"}, 404

        reviews = list(db.reviews.find(
            {"product_id": product_id},
            {"_id": 0, "text": 1, "rating": 1, "title": 1,
             "prediction": 1, "reasons": 1}
        ))

        return {
            "id": prod["id"],
            "name": prod["name"],
            "asin": prod.get("asin", ""),
            "stats": prod.get("stats", {}),
            "reviews": reviews
        }

    prod = get_browser_db().get("products", {}).get(product_id)
    if not prod:
        return {"error": "Product not found"}, 404

    return {
        "id": prod["id"],
        "name": prod["name"],
        "asin": prod.get("asin", ""),
        "stats": prod.get("stats", {}),
        "reviews": prod.get("reviews", []),
    }


@app.get("/health")
def health_check():
    mongo_status = "connected" if mongo_available() else "unavailable (using browser_data.json fallback)"
    return {
        "status": "ok",
        "database": DB_NAME,
        "mongodb": mongo_status,
        "browser_data": "loaded" if get_browser_db().get("products") else "empty",
    }