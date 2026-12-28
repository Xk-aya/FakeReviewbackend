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


@app.post("/analyze_url")
def analyze_url(req: URLRequest):
    """
    Parse product URL and analyze its reviews.
    For demo: extracts ASIN from Amazon URL, returns mock product reviews.
    """
    url = req.url.strip()

    # Extract ASIN from Amazon URL patterns
    asin_match = re.search(r'/(?:dp|gp/product)/([A-Z0-9]{10})', url)
    if not asin_match:
        asin_match = re.search(r'([A-Z0-9]{10})', url)

    asin = asin_match.group(1) if asin_match else None

    if asin and asin in MOCK_PRODUCTS:
        product = MOCK_PRODUCTS[asin]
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
            "asin": asin,
            "product_name": product["name"],
            "category": product["category"],
            "total_reviews": len(reviews),
            "flagged_count": len(flagged),
            "suspicious_pct": round(len(flagged) / len(reviews) * 100, 1),
            "top_suspicious": top_suspicious,
            "all_results": all_results,
        }
    else:
        # Return demo with default product
        demo_flagged = [
            {"index": 0, "text": "Absolutely amazing!!! Best ever!!! Must buy!!!", "label": "fake", "confidence": 0.87, "proba_fake": 0.87, "reasons": ["Excessive exclamation marks", "Exaggerated sentiment"]},
            {"index": 3, "text": "Changed my life!!! Must buy!!!", "label": "fake", "confidence": 0.91, "proba_fake": 0.91, "reasons": ["Exaggerated sentiment", "Template/recommend phrase"]},
        ]
        return {
            "status": "demo_mode",
            "message": "ASIN not found in demo database. Showing sample analysis.",
            "asin": asin or "DEMO",
            "product_name": "Demo Product",
            "total_reviews": 5,
            "flagged_count": 2,
            "suspicious_pct": 40.0,
            "top_suspicious": demo_flagged,
            "flagged": demo_flagged,
        }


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