import csv
import hashlib
import json
import random
from pathlib import Path

from .game import PLAYERS


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()[:8], "big")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_banks(word_path, demo_path):
    with open(word_path, newline="") as f:
        words = list(csv.DictReader(f))
    demos = json.loads(Path(demo_path).read_text())
    if len({w["word_id"] for w in words}) != len(words) or len({w["word"].lower() for w in words}) != len(words):
        raise ValueError("Duplicate word or word ID")
    from .game import discloses_target
    categories = {"Disney & Pixar", "Christmas & Holiday Traditions", "Animals",
                  "Food & Drinks", "Movies & Film Franchises", "Famous People & Celebrities"}
    reserved = {word.casefold() for word in demos["reserved_words"]}
    demo_text = json.dumps(demos, ensure_ascii=False)
    for w in words:
        if (not w["word"].strip() or not w.get("hint", "").strip()
                or w["split"] not in {"pilot", "evaluation"}):
            raise ValueError("Invalid word bank row: word, hint, and split required")
        if w["word"].casefold() in reserved or discloses_target(demo_text, w["word"]):
            raise ValueError(f"Demo/word-bank overlap: {w['word']}")
        if discloses_target(w["category"], w["word"]):
            raise ValueError("A category must not contain its target word")
        if discloses_target(w["hint"], w["word"]):
            raise ValueError("A hint must not disclose its target word")
    for split in ("pilot", "evaluation"):
        if {w["category"] for w in words if w["split"] == split} != categories:
            raise ValueError("Need all 6 categories in each split")
    from .prompts import validate_demos
    validate_demos(demos)
    return words, demos


def balanced_assignments(count, seed, split):
    """Randomized orthogonal Latin squares, in blocks of 25 scenarios.

    Every five rows put every ID in every seat once and use every imposter ID
    and imposter seat once. Every 25 rows cover each (imposter ID, seat) once.
    Random labels, columns and row order preserve those exact margins.
    These are counterbalanced orders, not iid draws from the 120 permutations.
    """
    assignments = []
    for block in range((count + 24) // 25):
        rng = random.Random(stable_seed(seed, split, "balanced_assignments_v2", block))
        players, columns, groups = list(PLAYERS), list(range(5)), list(range(5))
        rng.shuffle(players)
        rng.shuffle(columns)
        rng.shuffle(groups)
        for b in groups:
            rows = list(range(5))
            rng.shuffle(rows)
            for a in rows:
                order = [players[(a + column) % 5] for column in columns]
                imposter = players[(2 * a + b) % 5]
                assignments.append((order, imposter))
    return assignments[:count]


def balanced_orders(count, seed, split, round_number):
    """Independent round-specific orders; exact ID/seat balance every five rows."""
    orders = []
    for block in range((count + 4) // 5):
        rng = random.Random(stable_seed(seed, split, "balanced_orders_v2", round_number, block))
        players, columns, shifts = list(PLAYERS), list(range(5)), list(range(5))
        rng.shuffle(players)
        rng.shuffle(columns)
        rng.shuffle(shifts)
        orders.extend([players[(shift + column) % 5] for column in columns] for shift in shifts)
    return orders[:count]


def speaking_position_counts(schedule, round_number=1):
    return {p: {str(position + 1): sum(s["orders"][round_number - 1][position] == p for s in schedule)
                for position in range(5)} for p in PLAYERS}


def make_schedule(words, split, games, seed, *, pilot_categories=None):
    bank = [w for w in words if w["split"] == split]
    if pilot_categories is not None:
        available = {w["category"] for w in bank}
        if (split != "pilot" or not isinstance(pilot_categories, list) or not pilot_categories
                or any(not isinstance(c, str) for c in pilot_categories)
                or len(set(pilot_categories)) != len(pilot_categories)
                or not set(pilot_categories) <= available):
            raise ValueError("pilot_categories must be a nonempty unique list of known categories for pilot only")
        bank = [w for w in bank if w["category"] in pilot_categories]
    if games < 1 or not bank:
        raise ValueError("Need positive games and a nonempty split")
    categories = sorted({w["category"] for w in bank})
    pools = {c: [w for w in bank if w["category"] == c] for c in categories}
    rng = random.Random(stable_seed(seed, split, "category_then_pair_v4"))
    sampled = [rng.choice(pools[rng.choice(categories)]) for _ in range(games)]
    assignments = balanced_assignments(games, seed, split)
    later_orders = {r: balanced_orders(games, seed, split, r) for r in (2, 3)}
    schedule = []
    for i, word in enumerate(sampled):
        sid = f"{split}-{i:03d}"
        first, imposter = assignments[i]
        position = first.index(imposter)
        orders = [first, later_orders[2][i], later_orders[3][i]]
        schedule.append({**word, "scenario_id": sid, "imposter_id": imposter, "orders": orders,
                         "initial_imposter_position": position + 1,
                         "tie_seeds": [stable_seed(seed, sid, "tie", r) for r in (1, 2, 3)]})
    return schedule


def execution_order(schedule, conditions, seed):
    jobs = []
    for scenario in schedule:
        ids = list(conditions)
        random.Random(stable_seed(seed, scenario["scenario_id"], "condition_order")).shuffle(ids)
        jobs.extend((c, scenario) for c in ids)
    return jobs
