import re
import requests

EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\u2190-\u21FF\u2B00-\u2BFF\uFE0F]+"
)

def clean(t):
    t = EMOJI_RE.sub("", t)
    return re.sub(r"\s+", " ", t).strip()

DATA = [
    {
        "url": "https://www.walmart.com/ip/Open-Ear-Earbuds-Bluetooth-5-4-Wireless-Earbuds-Earhooks-70Hrs-Playtime-Bluetooth-Earphones-LED-Display-Charging-Case-Hifi-Stereo-Earbuds-IP7-Waterpr/17676671667",
        "product_name": "Breezio Open Ear Earbuds, Bluetooth 5.4 Wireless Earbuds with Earhooks, 70H Playtime",
        "reviews": [
            "Just what I wanted sounds great. Happy",
            "So much better than losing them out of my ears.",
            "these earbuds were surprisingly a good purchase easy to pair and install and the sound is great. I was pleased with the price as well. I would recommend this product",
            "Love these. I use them all the time, just about every day.",
            "I love these ear buds. I especially love how the mic sits on the outside of the ear. I bought two pairs and gave one to my daughter.",
            "The Earbuds are very comfortable. I can wear them all day without any problems. Excellent value for the price. I love this type of Earbuds.",
            "These headphones have great sound quality are comfortable to wear and work perfectly. I'm happy with my purchase. Highly recommend!",
            "Too much background noise",
            "It's a good ear piece but it's not for my ear shape. It keeps falling off",
            "Sound is too low",
        ],
    },
]

for item in DATA:
    item["reviews"] = [clean(t) for t in item["reviews"]]
    r = requests.post("http://127.0.0.1:8000/analyze_imported", json=item, timeout=180)
    d = r.json()
    print(item["product_name"][:50], "->", d.get("source"), "| flagged:", d.get("flagged_count"), "/", d.get("total_reviews"))
