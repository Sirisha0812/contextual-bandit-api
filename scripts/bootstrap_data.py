"""Bootstrap script: populates the database with synthetic products, users, and interactions.

Generates:
    - 1,000 realistic e-commerce products across 7 categories
    - 100 user profiles with distinct archetypes
    - 10,000 historical interactions to warm-start the bandit model
    - Initializes LinUCB arm state in Redis for all products

Usage:
    docker compose exec app python -m scripts.bootstrap_data
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import sys
import uuid
from datetime import datetime, timedelta

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

# Allow running as module from project root
sys.path.insert(0, ".")

from app.core.bandits.linucb import LinUCB
from app.core.bandits.thompson_sampling import ThompsonSampling
from app.core.bandits.epsilon_greedy import EpsilonGreedy
from app.core.config import settings
from app.core.features import DIMENSION, encode_context
from app.db.models import Base, Experiment, Interaction, Product
from app.db.session import get_redis
from app.models.schemas import AlgorithmType, RewardType, REWARD_VALUES, UserContext

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ─── Product catalog ──────────────────────────────────────────────────────────

CATALOG: dict[str, list[dict]] = {
    "electronics": [
        {"prefix": "Wireless", "items": ["Earbuds", "Headphones", "Speaker", "Charger", "Mouse", "Keyboard"]},
        {"prefix": "Smart", "items": ["Watch", "Display", "Thermostat", "Scale", "Lock", "Camera"]},
        {"prefix": "USB-C", "items": ["Hub", "Cable", "Adapter", "Dock", "SSD"]},
        {"prefix": "Bluetooth", "items": ["Tracker", "Receiver", "Transmitter", "Controller"]},
        {"prefix": "Portable", "items": ["Monitor", "Projector", "Battery Pack", "Fan"]},
    ],
    "clothing": [
        {"prefix": "Classic", "items": ["T-Shirt", "Polo", "Oxford Shirt", "Chinos", "Jeans"]},
        {"prefix": "Athletic", "items": ["Shorts", "Tank Top", "Joggers", "Hoodie", "Windbreaker"]},
        {"prefix": "Premium", "items": ["Blazer", "Dress Shirt", "Wool Pants", "Cashmere Sweater"]},
        {"prefix": "Casual", "items": ["Denim Jacket", "Flannel Shirt", "Cargo Pants", "Sneakers"]},
        {"prefix": "Eco", "items": ["Organic Cotton Tee", "Recycled Fleece", "Bamboo Socks", "Hemp Backpack"]},
    ],
    "home": [
        {"prefix": "Minimalist", "items": ["Desk Lamp", "Wall Clock", "Bookshelf", "Storage Bin"]},
        {"prefix": "Kitchen", "items": ["Knife Set", "Cutting Board", "Blender", "Coffee Maker", "Air Fryer"]},
        {"prefix": "Bathroom", "items": ["Towel Set", "Shower Head", "Organizer", "Mirror"]},
        {"prefix": "Bedding", "items": ["Duvet Cover", "Pillow Set", "Sheet Set", "Mattress Topper"]},
        {"prefix": "Decor", "items": ["Throw Pillow", "Candle Set", "Plant Pot", "Wall Art"]},
    ],
    "beauty": [
        {"prefix": "Natural", "items": ["Face Serum", "Moisturizer", "Lip Balm", "Body Lotion"]},
        {"prefix": "Professional", "items": ["Hair Dryer", "Curling Iron", "Makeup Brush Set"]},
        {"prefix": "Korean", "items": ["Sheet Mask Pack", "Toner", "Essence", "Sunscreen"]},
        {"prefix": "Men's", "items": ["Beard Oil", "Face Wash", "Cologne", "Shaving Kit"]},
        {"prefix": "Organic", "items": ["Shampoo Bar", "Deodorant", "Face Oil", "Body Butter"]},
    ],
    "sports": [
        {"prefix": "Pro", "items": ["Yoga Mat", "Resistance Bands", "Jump Rope", "Foam Roller"]},
        {"prefix": "Outdoor", "items": ["Hiking Boots", "Water Bottle", "Backpack", "Sunglasses"]},
        {"prefix": "Training", "items": ["Dumbbells", "Kettlebell", "Pull-Up Bar", "Ab Wheel"]},
        {"prefix": "Recovery", "items": ["Massage Gun", "Compression Socks", "Ice Pack", "Stretch Strap"]},
        {"prefix": "Running", "items": ["GPS Watch", "Shoes", "Belt Bag", "Reflective Vest"]},
    ],
    "books": [
        {"prefix": "Bestselling", "items": ["Fiction Novel", "Thriller", "Mystery", "Romance"]},
        {"prefix": "Technical", "items": ["Python Handbook", "ML Textbook", "System Design Guide", "SQL Manual"]},
        {"prefix": "Self-Help", "items": ["Habits Guide", "Mindfulness Book", "Career Playbook"]},
        {"prefix": "Business", "items": ["Strategy Book", "Leadership Manual", "Marketing Guide"]},
        {"prefix": "Creative", "items": ["Art Book", "Photography Guide", "Writing Craft", "Design Thinking"]},
    ],
    "food": [
        {"prefix": "Gourmet", "items": ["Olive Oil", "Chocolate Box", "Coffee Beans", "Tea Collection"]},
        {"prefix": "Healthy", "items": ["Protein Bars", "Mixed Nuts", "Granola", "Superfood Powder"]},
        {"prefix": "International", "items": ["Ramen Pack", "Spice Set", "Hot Sauce Collection", "Pasta Kit"]},
        {"prefix": "Snack", "items": ["Trail Mix", "Dried Fruit", "Popcorn Variety", "Cookie Box"]},
        {"prefix": "Organic", "items": ["Honey Jar", "Matcha Powder", "Coconut Oil", "Chia Seeds"]},
    ],
}

BRANDS = {
    "electronics": ["TechFlow", "NovaTech", "ZenithGear", "PulseAudio", "CoreLink"],
    "clothing": ["UrbanThread", "EcoWear", "AthleticPrime", "NordStitch", "ModeVault"],
    "home": ["NestCraft", "PureHome", "MinimalLiving", "CookMaster", "CozyNest"],
    "beauty": ["GlowLab", "NaturaSkin", "VelvetTouch", "FreshFace", "AuraBeauty"],
    "sports": ["PeakForm", "TrailBlaze", "IronCore", "FlexFit", "VelocityGear"],
    "books": ["PageTurn Press", "InkWell", "Horizon Books", "Vertex Publishing", "LightRead"],
    "food": ["HarvestGold", "PureBite", "TasteVoyage", "NutriCraft", "GreenPantry"],
}

PRICE_RANGES = {
    "electronics": (15.99, 299.99),
    "clothing": (19.99, 189.99),
    "home": (12.99, 249.99),
    "beauty": (8.99, 89.99),
    "sports": (14.99, 199.99),
    "books": (9.99, 49.99),
    "food": (7.99, 59.99),
}


def generate_products(n: int = 1000) -> list[Product]:
    """Generate n realistic products across all categories."""
    products: list[Product] = []
    seen_names: set[str] = set()
    categories = list(CATALOG.keys())

    while len(products) < n:
        category = random.choice(categories)
        group = random.choice(CATALOG[category])
        item_base = random.choice(group["items"])
        prefix = group["prefix"]
        brand = random.choice(BRANDS[category])

        name = f"{prefix} {item_base}"
        if name in seen_names:
            # Add color/variant to deduplicate
            variant = random.choice(["Black", "White", "Navy", "Gray", "Red", "Green", "Blue", "Rose"])
            name = f"{prefix} {item_base} - {variant}"
        if name in seen_names:
            continue
        seen_names.add(name)

        lo, hi = PRICE_RANGES[category]
        price = round(random.uniform(lo, hi), 2)

        products.append(
            Product(
                item_id=f"prod_{len(products):04d}",
                name=name,
                category=category,
                subcategory=prefix.lower(),
                price=price,
                avg_rating=round(random.uniform(3.0, 5.0), 1),
                review_count=random.randint(5, 2000),
                brand=brand,
                description=f"{brand} {name} — high-quality {category} product.",
                features={
                    "color": random.choice(["black", "white", "navy", "gray", "red"]),
                    "material": random.choice(["premium", "standard", "eco-friendly"]),
                    "new_arrival": random.random() < 0.2,
                    "bestseller": random.random() < 0.15,
                },
            )
        )

    return products


# ─── User archetypes ──────────────────────────────────────────────────────────

ARCHETYPES = {
    "budget_shopper": {
        "price_sensitivity": "high",
        "preferred_categories": ["food", "books", "clothing"],
        "age_range": (22, 35),
        "device_weights": {"mobile": 0.6, "desktop": 0.3, "tablet": 0.1},
        "purchase_prob": 0.08,
        "click_prob": 0.35,
    },
    "tech_enthusiast": {
        "price_sensitivity": "low",
        "preferred_categories": ["electronics", "books"],
        "age_range": (20, 40),
        "device_weights": {"desktop": 0.5, "mobile": 0.4, "tablet": 0.1},
        "purchase_prob": 0.15,
        "click_prob": 0.45,
    },
    "fitness_focused": {
        "price_sensitivity": "medium",
        "preferred_categories": ["sports", "food", "beauty"],
        "age_range": (18, 45),
        "device_weights": {"mobile": 0.7, "desktop": 0.2, "tablet": 0.1},
        "purchase_prob": 0.12,
        "click_prob": 0.40,
    },
    "home_decorator": {
        "price_sensitivity": "medium",
        "preferred_categories": ["home", "beauty"],
        "age_range": (25, 55),
        "device_weights": {"desktop": 0.4, "tablet": 0.3, "mobile": 0.3},
        "purchase_prob": 0.10,
        "click_prob": 0.38,
    },
    "impulse_buyer": {
        "price_sensitivity": "low",
        "preferred_categories": ["clothing", "beauty", "electronics", "food"],
        "age_range": (18, 35),
        "device_weights": {"mobile": 0.8, "desktop": 0.15, "tablet": 0.05},
        "purchase_prob": 0.20,
        "click_prob": 0.55,
    },
}


def generate_users(n: int = 100) -> list[dict]:
    """Generate n synthetic user profiles from archetypes."""
    users: list[dict] = []
    archetype_names = list(ARCHETYPES.keys())

    for i in range(n):
        archetype_name = archetype_names[i % len(archetype_names)]
        arch = ARCHETYPES[archetype_name]

        age = random.randint(*arch["age_range"])
        device = random.choices(
            list(arch["device_weights"].keys()),
            weights=list(arch["device_weights"].values()),
        )[0]

        users.append({
            "user_id": f"user_{i:04d}",
            "archetype": archetype_name,
            "age": age,
            "gender": random.choice(["male", "female", "non-binary"]),
            "device": device,
            "location": random.choice(["US", "UK", "DE", "JP", "IN", "BR", "CA"]),
            "price_sensitivity": arch["price_sensitivity"],
            "preferred_categories": arch["preferred_categories"],
            "previous_purchases": random.randint(0, 50),
            "purchase_prob": arch["purchase_prob"],
            "click_prob": arch["click_prob"],
        })

    return users


def _pick_reward(user: dict, product: Product) -> tuple[RewardType, float]:
    """Simulate a reward based on user archetype and product match."""
    # Higher reward probability if product category matches user preferences
    category_match = product.category in user["preferred_categories"]
    click_prob = user["click_prob"] * (1.5 if category_match else 0.6)
    click_prob = min(click_prob, 0.9)

    roll = random.random()
    if roll > click_prob:
        return RewardType.NONE, 0.0

    # Among those who click, determine reward level
    reward_roll = random.random()
    purchase_prob = user["purchase_prob"] * (1.3 if category_match else 0.7)

    if reward_roll < purchase_prob:
        return RewardType.PURCHASE, 1.0
    elif reward_roll < purchase_prob + 0.15:
        return RewardType.ADD_TO_CART, 0.7
    elif reward_roll < purchase_prob + 0.30:
        return RewardType.DWELL, 0.5
    else:
        return RewardType.CLICK, 0.3


def generate_interactions(
    users: list[dict],
    products: list[Product],
    n: int = 10_000,
) -> list[Interaction]:
    """Generate n historical interactions to warm-start the model."""
    interactions: list[Interaction] = []
    algos = [a.value for a in AlgorithmType]
    now = datetime.utcnow()

    for i in range(n):
        user = random.choice(users)
        product = random.choice(products)
        reward_type, reward = _pick_reward(user, product)
        algo = random.choice(algos)

        tod = random.choice(["morning", "afternoon", "evening", "night"])
        dow = random.choice(["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"])

        ctx = {
            "user_id": user["user_id"],
            "age": user["age"],
            "gender": user["gender"],
            "device": user["device"],
            "location": user["location"],
            "time_of_day": tod,
            "day_of_week": dow,
            "session_duration_seconds": random.randint(10, 1800),
            "previous_purchases": user["previous_purchases"],
            "price_sensitivity": user["price_sensitivity"],
            "preferred_categories": user["preferred_categories"],
        }

        created_at = now - timedelta(hours=random.randint(1, 168))

        interactions.append(
            Interaction(
                request_id=str(uuid.uuid4()),
                user_id=user["user_id"],
                item_id=product.item_id,
                context=ctx,
                algorithm=algo,
                score=round(random.uniform(-1.0, 2.0), 4),
                rank=random.randint(1, 10),
                reward=reward,
                reward_type=reward_type.value,
                created_at=created_at,
                feedback_at=created_at + timedelta(seconds=random.randint(5, 600)) if reward > 0 else None,
            )
        )

    return interactions


async def initialize_model_state(products: list[Product], interactions: list[Interaction]) -> None:
    """Initialize bandit arm state in Redis using historical interactions."""
    redis = await get_redis()
    linucb = LinUCB(redis, dimension=DIMENSION)
    thompson = ThompsonSampling(redis, dimension=DIMENSION)
    epsilon = EpsilonGreedy(redis, dimension=DIMENSION)

    # Initialize all arms
    logger.info("Initializing %d arms in Redis...", len(products))
    for product in products:
        await linucb.initialize_arm(product.item_id)
        await thompson.initialize_arm(product.item_id)
        await epsilon.initialize_arm(product.item_id)

    # Warm-start with historical interactions that had positive reward
    positive = [ix for ix in interactions if ix.reward > 0]
    logger.info("Warm-starting model with %d positive interactions...", len(positive))

    bandits = {
        "linucb": linucb,
        "thompson_sampling": thompson,
        "epsilon_greedy": epsilon,
    }

    for i, ix in enumerate(positive):
        ctx_data = ix.context or {}
        try:
            user_ctx = UserContext(**ctx_data)
            context_vector = encode_context(user_ctx)
        except Exception:
            continue

        bandit = bandits.get(ix.algorithm)
        if bandit:
            await bandit.update(ix.item_id, context_vector, ix.reward)

        if (i + 1) % 500 == 0:
            logger.info("  Processed %d / %d warm-start updates", i + 1, len(positive))

    arm_count = await linucb.get_arm_count()
    logger.info("Model initialization complete. Active arms: %d", arm_count)


async def main() -> None:
    logger.info("=" * 60)
    logger.info("CONTEXTUAL BANDIT - BOOTSTRAP DATA GENERATION")
    logger.info("=" * 60)

    engine = create_async_engine(settings.postgres_dsn, echo=False)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    # Create tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created")

    async with session_factory() as session:
        # Check if data already exists
        result = await session.execute(text("SELECT COUNT(*) FROM products"))
        count = result.scalar()
        if count and count > 0:
            logger.info("Database already contains %d products. Skipping product generation.", count)
        else:
            # Generate products
            products = generate_products(1000)
            session.add_all(products)
            await session.commit()
            logger.info("Inserted %d products", len(products))

        # Fetch products for interaction generation
        from sqlalchemy import select
        result = await session.execute(select(Product))
        all_products = list(result.scalars().all())

        # Generate users
        users = generate_users(100)
        logger.info("Generated %d user profiles", len(users))

        # Check interaction count
        result = await session.execute(text("SELECT COUNT(*) FROM interactions"))
        ix_count = result.scalar()
        if ix_count and ix_count > 0:
            logger.info("Database already contains %d interactions. Skipping.", ix_count)
            interactions = []
        else:
            interactions = generate_interactions(users, all_products, 10_000)
            # Batch insert
            batch_size = 1000
            for i in range(0, len(interactions), batch_size):
                session.add_all(interactions[i : i + batch_size])
                await session.flush()
                logger.info("  Inserted interactions batch %d/%d", i // batch_size + 1, len(interactions) // batch_size)
            await session.commit()
            logger.info("Inserted %d interactions", len(interactions))

        # Create default experiment
        result = await session.execute(text("SELECT COUNT(*) FROM experiments"))
        if (result.scalar() or 0) == 0:
            experiment = Experiment(
                experiment_id="exp_default_001",
                name="Default A/B Test",
                description="LinUCB (70%) vs Thompson Sampling (20%) vs Epsilon-Greedy (10%)",
                algorithms=["linucb", "thompson_sampling", "epsilon_greedy"],
                traffic_allocation={
                    "linucb": 0.70,
                    "thompson_sampling": 0.20,
                    "epsilon_greedy": 0.10,
                },
                status="active",
            )
            session.add(experiment)
            await session.commit()
            logger.info("Created default experiment")

    # Initialize model state in Redis
    if interactions:
        await initialize_model_state(all_products, interactions)
    else:
        # Just ensure arms are initialized
        redis = await get_redis()
        linucb = LinUCB(redis, dimension=DIMENSION)
        arm_count = await linucb.get_arm_count()
        if arm_count == 0:
            await initialize_model_state(all_products, [])

    await engine.dispose()

    logger.info("=" * 60)
    logger.info("BOOTSTRAP COMPLETE")
    logger.info("  Products: 1,000")
    logger.info("  Users: 100 (5 archetypes)")
    logger.info("  Interactions: 10,000")
    logger.info("  Model state: initialized in Redis")
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
