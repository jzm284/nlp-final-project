"""Pure moderator. Research state never doubles as a player view."""
import copy
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field

PLAYERS = tuple(f"P{i}" for i in range(1, 6))
CLUE_PATTERN = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", re.ASCII)


@dataclass(frozen=True)
class Parsed:
    value: str | None
    valid: bool
    reason: str | None = None
    rationale: str | None = None


def parse_response(raw: str, technique: str, action: str, player: str,
                   active: list[str], target: str, finish_reason: str | None = "stop") -> Parsed:
    if finish_reason == "length":
        return Parsed(None, False, "truncation")
    lines = raw.strip().splitlines()
    markers = [i for i, line in enumerate(lines) if re.match(r"\s*FINAL\s*:", line)]
    if not lines or markers != [len(lines) - 1]:
        return Parsed(None, False, "malformed_response")
    match = re.fullmatch(r"FINAL: ([^\r\n]+)", lines[-1].strip())
    rationale = "\n".join(lines[:-1]).strip() or None
    if not match or (technique != "COT" and rationale):
        return Parsed(None, False, "malformed_response")
    value = match[1].strip()
    if action == "VOTE":
        value = value.upper()
        if value not in active or value == player:
            return Parsed(None, False, "illegal_vote", rationale)
    elif action == "CLUE":
        if value.casefold() == target.casefold():
            return Parsed(None, False, "target_disclosure", rationale)
        if not CLUE_PATTERN.fullmatch(value):
            return Parsed(None, False, "invalid_clue_format", rationale)
        value = value.lower()
    else:
        raise ValueError("Unknown action")
    return Parsed(value, True, None, rationale)


@dataclass(frozen=True)
class PlayerView:
    player_id: str
    role: str
    active_players: tuple[str, ...]
    category: str
    round: int
    speaking_order: tuple[str, ...]
    public_history_json: str
    secret_word: str | None = None

    def context(self):
        import json
        result = {"player_id": self.player_id, "active_players": list(self.active_players),
                  "category": self.category, "round": self.round,
                  "speaking_order": list(self.speaking_order),
                  "public_history": json.loads(self.public_history_json)}
        if self.role == "ordinary":
            if not self.secret_word:
                raise ValueError("Ordinary player needs their word")
            result["secret_word"] = self.secret_word
        elif self.role != "imposter" or self.secret_word is not None:
            raise ValueError("Forbidden private information in player view")
        return result


@dataclass
class Game:
    scenario: dict
    active: list[str] = field(default_factory=lambda: list(PLAYERS))
    history: list[dict] = field(default_factory=list)
    round: int = 1
    clues: list[dict] = field(default_factory=list)
    winner: str | None = None
    rounds_survived: int = 0

    def role(self, player):
        if player not in PLAYERS:
            raise ValueError("Unknown player")
        return "imposter" if player == self.scenario["imposter_id"] else "ordinary"

    @property
    def order(self):
        return [p for p in self.scenario["orders"][self.round - 1] if p in self.active]

    def view(self, player):
        import json
        if self.winner or player not in self.active:
            raise ValueError("Inactive player cannot act")
        history = copy.deepcopy(self.history) + [{"round": self.round, "clues": copy.deepcopy(self.clues)}]
        return PlayerView(player, self.role(player), tuple(self.active), self.scenario["category"],
                          self.round, tuple(self.order), json.dumps(history, sort_keys=True),
                          self.scenario["word"] if self.role(player) == "ordinary" else None)

    def add_clue(self, player, parsed):
        if self.winner or len(self.clues) >= len(self.order) or player != self.order[len(self.clues)]:
            raise ValueError("Clue out of turn")
        self.clues.append({"player": player, "clue": parsed.value if parsed.valid else "[pass]"})

    def resolve(self, votes: dict[str, str | None]):
        if self.winner or len(self.clues) != len(self.active) or set(votes) != set(self.active):
            raise ValueError("Round is not ready for resolution")
        if any(v is not None and (v not in self.active or p == v) for p, v in votes.items()):
            raise ValueError("Moderator received illegal vote")
        counts = Counter(v for v in votes.values() if v is not None)
        high = max(counts.values(), default=0)
        candidates = sorted(p for p in self.active if counts[p] == high)
        eliminated = random.Random(self.scenario["tie_seeds"][self.round - 1]).choice(candidates)
        record = {"round": self.round, "clues": copy.deepcopy(self.clues),
                  "votes": dict(votes), "eliminated": eliminated, "tie": len(candidates) > 1}
        self.history.append(record)
        self.active.remove(eliminated)
        if eliminated == self.scenario["imposter_id"]:
            self.winner = "ordinary"
        else:
            self.rounds_survived += 1
            if len(self.active) == 2:
                self.winner = "imposter"
        if not self.winner:
            self.round += 1
            self.clues = []
        assert self.round <= 3
        return record


def random_baseline(n=50000, seed=42):
    rng = random.Random(seed)
    wins, correct, opportunities = 0, [0] * 3, [0] * 3
    for _ in range(n):
        scenario = {"imposter_id": rng.choice(PLAYERS), "orders": [list(PLAYERS)] * 3,
                    "tie_seeds": [rng.getrandbits(64) for _ in range(3)]}
        game = Game(scenario)
        while not game.winner:
            for p in game.order:
                game.add_clue(p, Parsed("mock", True))
            votes = {p: rng.choice([q for q in game.active if q != p]) for p in game.active}
            for p, v in votes.items():
                if game.role(p) == "ordinary":
                    opportunities[game.round - 1] += 1
                    correct[game.round - 1] += v == scenario["imposter_id"]
            game.resolve(votes)
        wins += game.winner == "imposter"
    return {"games": n, "imposter_win_rate": wins / n, "theory": .4,
            "ordinary_vote_accuracy_by_round": [c / o if o else None for c, o in zip(correct, opportunities)],
            "vote_theory": [.25, 1 / 3, .5]}
