"""
Prepare MongoDB database for Product Browser.
Usage: python prepare_mongodb_data.py
"""
import random
import sys
from pathlib import Path
from pymongo import MongoClient

random.seed(42)

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "fake_review_db"

client = MongoClient(MONGO_URI)
db = client[DB_NAME]

# Clear existing data
db.categories.drop()
db.products.drop()
db.reviews.drop()

# ============================================================================
# CATEGORY CONFIGURATION
# ============================================================================
CATEGORY_TREE = [
    {
        "id": "personal_care",
        "name": "Beauty & Personal Care",
        "subcategories": [
            {
                "id": "beauty_skincare",
                "name": "Skincare",
                "source": "All_Beauty",
                "product_names": [
                    "L'Oreal Paris Revitalift Moisturizer", "Neutrogena Hydro Boost Gel-Cream",
                    "CeraVe Hydrating Facial Cleanser", "The Ordinary Niacinamide 10%",
                    "Olay Regenerist Micro-Sculpting Cream", "La Roche-Posay Toleriane Cleanser",
                    "Estee Lauder Advanced Night Repair", "SK-II Facial Treatment Essence",
                    "Clinique Moisture Surge 72H", "Kiehl's Ultra Facial Cream",
                    "Paula's Choice Skin Perfecting 2% BHA", "Drunk Elephant C-Firma Day Serum",
                    "Tatcha The Water Cream", "Glow Recipe Watermelon Glow Niacinamide Dew Drops",
                    "Sunday Riley Good Genes All-In-One Lactic Acid Treatment",
                    "Laneige Lip Sleeping Mask Berry", "Innisfree Green Tea Seed Serum",
                    "COSRX Advanced Snail 96 Mucin Power Essence", "Bioderma Sensibio H2O Micellar Water",
                    "Mario Badescu Facial Spray with Aloe Herbs and Rosewater",
                    "First Aid Beauty Ultra Repair Cream", "Tretinoin Cream 0.025%",
                    "Cetaphil Daily Facial Cleanser", "Aveeno Daily Moisturizing Lotion",
                    "Eucerin Advanced Repair Cream", "Vanicream Gentle Facial Cleanser",
                    "Youth to the People Superfood Cleanser", "Farmacy Honey Potion Renewing Antioxidant Mask",
                    "Dr. Jart+ Cicapair Tiger Grass Color Correcting Treatment",
                    "Herbivore Botanicals Pink Cloud Soft Moisture Cream",
                    "Summer Fridays Jet Lag Mask", "Glow Recipe Avocado Melt Retinol Eye Sleeping Mask",
                    "Fenty Skin Fat Water Pore-Refining Toner Serum",
                    "Charlotte Tilbury Magic Cream Moisturizer", "Dr. Dennis Gross Alpha Beta Universal Daily Peel",
                    "Murad Rapid Dark Spot Correcting Serum", "SkinCeuticals C E Ferulic Serum",
                    "Tata Harper Resurfacing Serum", "Augustinus Bader The Rich Cream",
                    "La Mer Crème de la Mer Moisturizing Cream", "Sisley Black Rose Skin Infusion Cream",
                    "Shiseido Ultimune Power Infusing Concentrate", "AmorePacific Vintage Single Extract Essence",
                    "Sulwhasoo First Care Activating Serum", "Hada Labo Gokujyun Premium Hyaluronic Lotion",
                    "Biore UV Aqua Rich Watery Essence SPF50+", "Banila Co Clean It Zero Cleansing Balm",
                    "Missha Time Revolution The First Treatment Essence",
                    "Beauty of Joseon Dynasty Cream", "Purito Centella Green Level Buffet Serum"
                ]
            }
        ]
    },
    {
        "id": "clothing",
        "name": "Fashion",
        "subcategories": [
            {
                "id": "clothing_accessories",
                "name": "Clothing, Shoes & Accessories",
                "source": "Clothing_Shoes_and_Jewelry",
                "product_names": [
                    "Nike Air Force 1 '07 White", "Levi's 501 Original Fit Jeans",
                    "Adidas Ultraboost 22 Running Shoes", "Calvin Klein Modern Cotton Bralette",
                    "Tommy Hilfiger Men's Classic Fit Polo", "Under Armour HeatGear Compression Shirt",
                    "Champion Reverse Weave Hoodie", "Lululemon Align High-Rise Pant 25",
                    "Patagonia Better Sweater Fleece Jacket", "The North Face 1996 Retro Nuptse Jacket",
                    "Carhartt Acrylic Watch Hat", "Ray-Ban RB3025 Aviator Sunglasses",
                    "Fossil Men's Grant Chronograph Watch", "Kate Spade New York Cameron Street Tote",
                    "Michael Kors Jet Set Travel Crossbody", "Coach Tabby Shoulder Bag 26",
                    "Gucci GG Marmont Matelassé Mini Bag", "Pandora Moments Heart Clasp Snake Chain Bracelet",
                    "Swarovski Attract Round Pendant Necklace", "Tiffany & Co. Return to Tiffany Heart Tag Pendant",
                    "Converse Chuck Taylor All Star High Top", "Vans Old Skool Core Classics",
                    "Dr. Martens 1460 Original 8-Eye Boot", "Timberland Men's 6\" Premium Waterproof Boot",
                    "Birkenstock Arizona Soft Footbed Sandal", "Crocs Classic Clog",
                    "UGG Classic Short II Boot", "Hunter Original Tall Rain Boot",
                    "Sperry Men's Authentic Original Boat Shoe", "Clarks Women's Breeze Sea Flip-Flop",
                    "New Balance 574 Core Sneaker", "ASICS Gel-Kayano 29 Running Shoes",
                    "Brooks Ghost 15 Neutral Running Shoe", "Hoka Clifton 9 Running Shoe",
                    "On Cloud 5 Sneaker", "Salomon Speedcross 6 Trail Running Shoes",
                    "Arc'teryx Atom LT Hoody Men's", "Fjallraven Kanken Classic Backpack",
                    "Herschel Little America Backpack", "JanSport SuperBreak One Backpack",
                    "North Face Jester Backpack", "Longchamp Le Pliage Original Tote Bag",
                    "Tory Burch Fleming Soft Convertible Shoulder Bag",
                    "Marc Jacobs The Snapshot Camera Bag", "Rebecca Minkoff Edie Crossbody Bag",
                    "Fossil Fiona Small Crossbody", "Coach Refined Pebble Leather Belt Bag",
                    "Nike Everyday Plus Cushioned Socks (6 Pairs)", "Calvin Klein Cotton Stretch Boxer Briefs (3 Pack)",
                    "Uniqlo Heattech Ultra Warm Crew Neck T-Shirt", "Everlane The Organic Cotton V-Neck"
                ]
            }
        ]
    },
    {
        "id": "food",
        "name": "Food & Beverages",
        "subcategories": [
            {
                "id": "food_beverage",
                "name": "Groceries, Drinks & Snacks",
                "source": "Grocery_and_Gourmet_Food",
                "product_names": [
                    "Starbucks Medium Roast Ground Coffee — Pike Place", "Kirkland Signature Organic Almond Butter",
                    "Lindt Lindor Milk Chocolate Truffles", "Ferrero Rocher Fine Hazelnut Chocolates 48 Count",
                    "Ghirardelli Intense Dark Chocolate Squares 72% Cacao", "Hershey's Milk Chocolate Bars (36 Count)",
                    "Godiva Assorted Chocolate Goldmark Gift Box", "Stumptown Coffee Roasters Hair Bender Whole Bean",
                    "La Colombe Corsica Dark Roast Ground Coffee", "Peet's Coffee Major Dickason's Blend Dark Roast",
                    "Twinings of London English Breakfast Tea Bags", "Harney & Sons Hot Cinnamon Spice Tea",
                    "Tazo Awake English Breakfast Black Tea", "Honest Tea Organic Fair Trade Honey Green Tea",
                    "GT's Synergy Raw Kombucha Gingerade", "Health-Ade Pink Lady Apple Kombucha",
                    "LaCroix Sparkling Water Variety Pack (24 Cans)", "San Pellegrino Sparkling Natural Mineral Water",
                    "Perrier Carbonated Mineral Water Lime Flavor", "Spindrift Sparkling Water Raspberry Lime (24 Pack)",
                    "Polar Seltzer Water Variety Pack", "Martinelli's Gold Medal Apple Juice",
                    "Naked Juice Mighty Mango Smoothie", "Odwalla Original Superfood Fruit Smoothie",
                    "Bolthouse Farms Daily Greens Juice", "Suja Organic Cold-Pressed Uber Greens Juice",
                    "Evolution Fresh Organic Green Devotion Cold-Pressed Juice",
                    "Kellogg's Special K Original Cereal", "Cheerios Whole Grain Oat Cereal Family Size",
                    "Honey Nut Cheerios Gluten Free Cereal", "Cinnamon Toast Crunch Breakfast Cereal",
                    "Frosted Flakes Breakfast Cereal", "Cascadian Farm Organic Honey Nut O's Cereal",
                    "Nature's Path Organic Heritage Flakes Cereal", "Bob's Red Mill Organic Old Fashioned Rolled Oats",
                    "Quaker Old Fashioned Rolled Oats", "Overnight Oats Variety Pack",
                    "RXBAR Whole Food Protein Bar Chocolate Sea Salt", "Kind Bars Dark Chocolate Nuts & Sea Salt",
                    "CLIF BAR Energy Bars White Chocolate Macadamia", "Luna Bar Lemonzest Nutrition Bar",
                    "Quest Nutrition Chocolate Chip Cookie Dough Protein Bar",
                    "Think! High Protein Bars Creamy Peanut Butter",
                    "ONE Protein Bars Birthday Cake", "GoMacro MacroBar Organic Vegan Protein Bar",
                    "Larabar Fruit & Nut Bar Apple Pie", "EPIC Provisions Chicken Sriracha Protein Bar"
                ]
            }
        ]
    },
    {
        "id": "electronics",
        "name": "Electronics",
        "subcategories": [
            {
                "id": "electronics_accessories",
                "name": "Tech Gadgets & Accessories",
                "source": "Electronics",
                "product_names": [
                    "Apple AirPods Pro (2nd Generation)", "Sony WH-1000XM5 Wireless Noise Canceling Headphones",
                    "Bose QuietComfort 45 Bluetooth Headphones", "Samsung Galaxy Buds2 Pro",
                    "JBL Tune 760NC Wireless Over-Ear Headphones", "Beats Studio3 Wireless Noise Cancelling Headphones",
                    "Sennheiser Momentum 4 Wireless Headphones", "Audio-Technica ATH-M50x Professional Studio Monitor Headphones",
                    "Shure SE215 PRO Wired Earbuds", "Logitech G Pro X Wireless Gaming Headset",
                    "Anker 737 Power Bank (PowerCore 24K)", "Apple 20W USB-C Power Adapter",
                    "Anker Nano II 65W GaN Charger", "Belkin MagSafe 3-in-1 Wireless Charging Stand",
                    "Samsung Wireless Charger Stand 15W", "Anker 633 Magnetic Battery (MagGo)",
                    "Native Union Snap 2-in-1 Magnetic Wireless Charger", "Mophie 3-in-1 Stand for MagSafe Charger",
                    "Amazon Basics USB-C to USB-C 2.0 Fast Charger Cable", "Anker USB-C to Lightning Cable (6ft)",
                    "Apple Lightning to USB Cable (2m)", "UGREEN USB-C Hub 7-in-1 Adapter",
                    "Anker 575 USB-C Docking Station (13-in-1)", "Caldigit TS4 Thunderbolt 4 Dock",
                    "Elgato Stream Deck MK.2", "Logitech C920x HD Pro Webcam",
                    "Razer Kiyo Pro Streaming Webcam", "Blue Yeti USB Microphone",
                    "Audio-Technica AT2020USB+ Cardioid Condenser USB Microphone",
                    "Elgato Wave:3 Premium USB Condenser Microphone",
                    "Samsung T7 Portable SSD 1TB", "SanDisk Extreme Portable SSD 1TB",
                    "Crucial X8 1TB Portable SSD", "WD My Passport SSD 1TB",
                    "Seagate Expansion Portable 2TB External Hard Drive", "Toshiba Canvio Basics 2TB Portable External Hard Drive",
                    "Amazon Fire TV Stick 4K Max", "Roku Streaming Stick 4K",
                    "Google Chromecast with Google TV (4K)", "Apple TV 4K (3rd Generation)",
                    "NVIDIA Shield TV Pro 4K HDR Streaming Media Player", "TiVo Stream 4K",
                    "Tile Mate (2022) Bluetooth Item Finder", "Apple AirTag (4 Pack)",
                    "Samsung SmartTag+ Bluetooth Tracker", "Chipolo ONE Spot Bluetooth Tracker",
                    "Ring Video Doorbell Pro 2", "Wyze Cam v3 Security Camera",
                    "Blink Outdoor 4 Wireless Smart Security Camera", "Arlo Pro 4 Spotlight Camera"
                ]
            }
        ]
    },
    {
        "id": "home",
        "name": "Home & Living",
        "subcategories": [
            {
                "id": "home_kitchen",
                "name": "Kitchen Appliances & Cookware",
                "source": "Home_and_Kitchen",
                "product_names": [
                    "Dyson V15 Detect Cordless Vacuum Cleaner", "Shark NV360 Navigator Lift-Away Deluxe Upright Vacuum",
                    "Bissell CleanView Swivel Pet Reach Vacuum", "iRobot Roomba i3+ EVO Self-Emptying Robot Vacuum",
                    "Roborock S7 MaxV Ultra Robot Vacuum and Mop", "Ecovacs Deebot X1 Omni Robot Vacuum",
                    "Instant Pot Duo 7-in-1 Electric Pressure Cooker", "Ninja AF101 Air Fryer",
                    "COSORI Pro II Air Fryer Oven Combo", "Philips Premium Airfryer XXL",
                    "Cuisinart TOA-60 Convection Toaster Oven Airfryer", "Breville Smart Oven Air Fryer Pro",
                    "KitchenAid Artisan Series 5-Qt. Stand Mixer", "Hamilton Beach Electric Stand Mixer",
                    "Dash Stand Mixer (Electric Everyday Use)", "NutriBullet Pro 900 Watt Blender",
                    "Vitamix 5200 Blender Professional-Grade", "Ninja BL770 Mega Kitchen System",
                    "Blendtec Total Classic Original Blender", "Magic Bullet Blender Small Silver",
                    "Keurig K-Elite Single-Serve K-Cup Coffee Maker", "Nespresso VertuoPlus Coffee and Espresso Maker",
                    "Breville Barista Express Espresso Machine", "De'Longhi Stilosa Manual Espresso Machine",
                    "Chemex Pour-Over Glass Coffeemaker", "Hario V60 Ceramic Coffee Dripper",
                    "AeroPress Coffee and Espresso Maker", "OXO Brew 8 Cup Coffee Maker",
                    "Cuisinart DCC-3200P1 Perfectemp Coffee Maker", "Mr. Coffee 12-Cup Coffee Maker",
                    "Le Creuset Enameled Cast Iron Dutch Oven 5.5 Qt.", "Lodge Pre-Seasoned Cast Iron Skillet 10.25 Inch",
                    "All-Clad D3 Stainless Steel Fry Pan 12 Inch", "T-fal Ultimate Hard Anodized Nonstick Cookware Set",
                    "Calphalon Premier Space Saving Nonstick Cookware Set", "Rachael Ray Cucina Nonstick Cookware Pots and Pans Set",
                    "Caraway Nonstick Ceramic Cookware Set", "Our Place Always Pan 2.0",
                    "Great Jones The Dutchess Dutch Oven", "Made In Cookware The Non Stick Set",
                    "Thermos Stainless King 40 Ounce Beverage Bottle", "Hydro Flask Wide Mouth Bottle with Flex Cap 32 oz",
                    "Yeti Rambler 20 oz Tumbler with MagSlider Lid", "Stanley Classic Vacuum Insulated Wide Mouth Bottle",
                    "Corkcicle Classic Triple-Insulated Coffee Mug", "Simple Modern Trek Tumbler with Handle 40oz",
                    "Owala FreeSip Insulated Stainless Steel Water Bottle 32oz",
                    "Zojirushi Stainless Steel Mug 16oz", "Contigo Autoseal West Loop Travel Mug 16oz"
                ]
            }
        ]
    }
]

SUBCATEGORY_MAP = {}
for cat in CATEGORY_TREE:
    for sub in cat["subcategories"]:
        SUBCATEGORY_MAP[sub["id"]] = {**sub, "parent_id": cat["id"], "parent_name": cat["name"]}


def load_csv_reviews(csv_path):
    import csv as csv_module
    reviews = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv_module.DictReader(f)
        for row in reader:
            text = row.get('text_') or row.get('text') or ''
            label = (row.get('label') or '').strip().upper()
            if text and label in ('CG', 'OR'):
                reviews.append({
                    "text": text,
                    "label": 1 if label == 'CG' else 0,  # 1 = fake, 0 = genuine
                })
    return reviews


def product_fake_ratio():
    """Realistic per-product fake-review burden: most products are mostly
    genuine, a minority show heavy manipulation. Tuned against the model's
    measured catch rate (0.978) and false-positive rate (0.069), so the
    predicted suspicious% lands as: <15% trusted / 15-30% mixed / >30% flagged.
    """
    roll = random.random()
    if roll < 0.50:
        return random.uniform(0.02, 0.08)    # displayed ~8-14%: Highly Trusted
    if roll < 0.85:
        return random.uniform(0.10, 0.25)    # displayed ~16-30%: Mixed
    return random.uniform(0.30, 0.60)        # displayed ~34-62%: Suspicious


def fake_rating():
    """Fake reviews are mostly 5-star (they exist to boost the product)."""
    return float(5 if random.random() < 0.8 else 4)


def genuine_rating():
    """Genuine reviews follow a realistic mixed distribution."""
    return float(random.choices([1, 2, 3, 4, 5], weights=[5, 10, 15, 30, 40])[0])


def generate_products(sub_id, all_reviews, target_count=50, reviews_per_product_range=(20, 50)):
    sub = SUBCATEGORY_MAP[sub_id]
    product_names = sub["product_names"]
    fake_pool = [r for r in all_reviews if r["label"] == 1]
    real_pool = [r for r in all_reviews if r["label"] == 0]
    random.shuffle(fake_pool)
    random.shuffle(real_pool)
    fake_idx = 0
    real_idx = 0

    def draw(pool, idx):
        if idx >= len(pool):
            idx = 0
            random.shuffle(pool)
        return pool[idx], idx + 1

    products = []
    reviews_to_insert = []

    for i in range(target_count):
        pid = f"{sub_id}_{i+1:03d}"
        n_reviews = random.randint(*reviews_per_product_range)
        ratio = product_fake_ratio()
        n_fake = min(n_reviews, max(0, round(n_reviews * ratio)))
        n_real = n_reviews - n_fake

        prod_reviews = []
        for _ in range(n_fake):
            r, fake_idx = draw(fake_pool, fake_idx)
            prod_reviews.append({
                "product_id": pid,
                "text": r["text"],
                "rating": fake_rating(),
                "title": "",
            })
        for _ in range(n_real):
            r, real_idx = draw(real_pool, real_idx)
            prod_reviews.append({
                "product_id": pid,
                "text": r["text"],
                "rating": genuine_rating(),
                "title": "",
            })
        random.shuffle(prod_reviews)

        products.append({
            "id": pid,
            "name": product_names[i % len(product_names)],
            "asin": f"DEMO{random.randint(1000000000, 9999999999)}",
            "subcategory_id": sub_id,
            "category_id": sub["parent_id"],
            "reviews": prod_reviews
        })
        reviews_to_insert.extend(prod_reviews)

    return products, reviews_to_insert


def predict_and_save(products_list):
    sys.path.insert(0, str(Path(__file__).parent))
    from predict import predict_single, get_reason_tags

    all_reviews = []
    for prod in products_list:
        all_reviews.extend(prod["reviews"])

    total = len(all_reviews)
    print(f"[Predict] Running model on {total} reviews...")

    for i, r in enumerate(all_reviews):
        try:
            result = predict_single(r["text"], r.get("rating"), use_ensemble=True)
            r["prediction"] = {
                "label": result["label"],
                "confidence": result["confidence"],
                "proba_fake": result["proba_fake"],
            }
            r["reasons"] = get_reason_tags(r["text"])[:3]
        except Exception as e:
            print(f"[WARN] Prediction failed: {e}")
            r["prediction"] = {"label": "genuine", "confidence": 0.5, "proba_fake": 0.5}
            r["reasons"] = []
        if (i + 1) % 100 == 0:
            print(f"[Predict] {i+1}/{total} done...")

    # Compute stats per product
    for prod in products_list:
        revs = prod["reviews"]
        total = len(revs)
        flagged = sum(1 for r in revs if r["prediction"]["label"] == "fake")
        prod["stats"] = {
            "total_reviews": total,
            "flagged_count": flagged,
            "suspicious_pct": round(flagged / total * 100, 1) if total else 0.0,
        }
        # Remove reviews from product doc (they go in separate collection)
        prod.pop("reviews")

    print(f"[Predict] Completed {total} predictions.")


def main():
    # Locate CSV
    backend_dir = Path(__file__).parent
    csv_candidates = [
        backend_dir.parent / "extracted" / "fake reviews dataset.csv",
        backend_dir.parent.parent / "extracted" / "fake reviews dataset.csv",
        backend_dir / "fake reviews dataset.csv",
    ]
    csv_path = None
    for c in csv_candidates:
        if c.exists():
            csv_path = c
            break

    if not csv_path:
        print("[ERROR] No CSV dataset found.")
        return

    all_reviews = load_csv_reviews(csv_path)
    print(f"[Load] Loaded {len(all_reviews)} reviews.")

    # Insert categories
    for cat in CATEGORY_TREE:
        cat_doc = {"id": cat["id"], "name": cat["name"], "subcategories": []}
        for sub in cat["subcategories"]:
            cat_doc["subcategories"].append({
                "id": sub["id"], "name": sub["name"]
            })
        db.categories.insert_one(cat_doc)
        print(f"[Category] Inserted: {cat['name']}")

    # Insert products and reviews
    all_products = []
    all_reviews_to_insert = []

    for cat in CATEGORY_TREE:
        for sub in cat["subcategories"]:
            sub_id = sub["id"]
            print(f"\n[Build] Processing: {sub['name']} ({sub_id})")
            prods, revs = generate_products(sub_id, all_reviews, target_count=50)
            all_products.extend(prods)
            all_reviews_to_insert.extend(revs)

    # Predict
    # Re-attach reviews to products for prediction
    for prod in all_products:
        sub_id = prod["subcategory_id"]
        pid = prod["id"]
        prod["reviews"] = [r for r in all_reviews_to_insert if r["product_id"] == pid]

    predict_and_save(all_products)

    # Insert into MongoDB
    if all_products:
        db.products.insert_many(all_products)
        print(f"[MongoDB] Inserted {len(all_products)} products.")

    if all_reviews_to_insert:
        db.reviews.insert_many(all_reviews_to_insert)
        print(f"[MongoDB] Inserted {len(all_reviews_to_insert)} reviews.")

    # Create indexes
    db.products.create_index("subcategory_id")
    db.products.create_index("id")
    db.reviews.create_index("product_id")

    print("\n[Done] MongoDB database ready.")
    print(f"[Done] Categories: {db.categories.count_documents({})}")
    print(f"[Done] Products: {db.products.count_documents({})}")
    print(f"[Done] Reviews: {db.reviews.count_documents({})}")


if __name__ == "__main__":
    main()
