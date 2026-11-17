"""
FastAPI backend — Fake Review Detection System (Demo 2)
Features: single prediction, batch, URL analysis, evaluation dashboard
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from predict import predict_single, predict_batch, get_evaluation, get_reason_tags
import re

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


@app.get("/")
def root():
    return {"status": "Fake Review Detector API v2 running", "features": ["predict", "batch", "url", "evaluate"]}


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

        flagged = []
        for i, r in enumerate(results):
            if r["label"] == "fake":
                flagged.append({
                    "index": i,
                    "text": reviews[i][:120],
                    **r,
                    "reasons": get_reason_tags(reviews[i])[:3]
                })

        return {
            "status": "success",
            "asin": asin,
            "product_name": product["name"],
            "category": product["category"],
            "total_reviews": len(reviews),
            "flagged_count": len(flagged),
            "suspicious_pct": round(len(flagged) / len(reviews) * 100, 1),
            "flagged": flagged,
            "all_results": results,
        }
    else:
        # Return demo with default product
        return {
            "status": "demo_mode",
            "message": "ASIN not found in demo database. Showing sample analysis.",
            "asin": asin or "DEMO",
            "product_name": "Demo Product",
            "total_reviews": 5,
            "flagged_count": 2,
            "suspicious_pct": 40.0,
            "flagged": [
                {"index": 0, "text": "Absolutely amazing!!! Best ever!!!", "label": "fake", "confidence": 0.87, "reasons": ["Excessive exclamation marks", "Exaggerated sentiment"]},
                {"index": 3, "text": "Changed my life!!! Must buy!!!", "label": "fake", "confidence": 0.91, "reasons": ["Exaggerated sentiment", "Template/recommend phrase"]},
            ],
        }


@app.get("/evaluate")
def evaluate():
    """Return classifier performance evaluation."""
    results = get_evaluation()
    return {
        "evaluation_results": results,
        "note": "Evaluated on 20% hold-out test set (8,086 reviews). Ensemble uses TF-IDF + Linguistic + Character features fused via meta-classifier.",
    }
