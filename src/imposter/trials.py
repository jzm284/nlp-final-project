import csv
import hashlib
import json
import random
import re
from collections import Counter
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
    demo_tokens = set(re.findall(r"[a-z]+", json.dumps(demos).lower()))
    for w in words:
        if not re.fullmatch("[a-zA-Z]+", w["word"]) or w["split"] not in {"pilot", "evaluation"} or not w["category"]:
            raise ValueError("Invalid word bank row")
        if w["word"].lower() in demo_tokens:
            raise ValueError(f"Demo/word-bank overlap: {w['word']}")
    counts = Counter(w["split"] for w in words)
    if counts["evaluation"] != 100 or counts["pilot"] < 5:
        raise ValueError("Need 100 evaluation targets and at least 5 pilot targets")
    evaluation_categories = Counter(w["category"] for w in words if w["split"] == "evaluation")
    if len(evaluation_categories) < 20 or min(evaluation_categories.values()) < 5:
        raise ValueError("Use 20 broad evaluation categories with 5 distinct targets each")
    for w in words:
        if w["word"].casefold() in re.findall(r"[a-z]+", w["category"].casefold()):
            raise ValueError("A category must not contain its target word")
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


def make_schedule(words, split, games, seed):
    bank = [w for w in words if w["split"] == split]
    if not 1 <= games <= len(bank):
        raise ValueError(f"--games must be 1..{len(bank)} for {split}; targets are not repeated")
    random.Random(stable_seed(seed, split, "words")).shuffle(bank)
    assignments = balanced_assignments(games, seed, split)
    later_orders = {r: balanced_orders(games, seed, split, r) for r in (2, 3)}
    schedule = []
    for i, word in enumerate(bank[:games]):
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
