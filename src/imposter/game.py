"""Pure moderator. Research state never doubles as a player view."""
import copy
import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field

PLAYERS = tuple(f"P{i}" for i in range(1, 6))
CLUE_PATTERN = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", re.ASCII)
PARSER_VERSION = "private-guess-v5"
LABEL_PATTERN = re.compile(r"(FINAL|CLUE|VOTE)\s*:\s*(.*)", re.IGNORECASE)


def discloses_target(value: str, target: str) -> bool:
    """Block direct lexical disclosures, not semantic associations or guesses.

    Includes regular plurals, bank-specific irregular plurals, possessives,
    hyphenated components, and spelling the target with separators. Avoid broad
    substring/stemming rules (e.g. 'price' should remain legal for 'rice').
    """
    def tokens(text):
        text = unicodedata.normalize("NFKD", text.casefold())
        return re.findall(r"[a-z]+", "".join(c for c in text if not unicodedata.combining(c)))
    target_parts = tokens(target)
    value_parts = tokens(value)
    if not target_parts:
        return False
    if len(target_parts) > 1:
        n = len(target_parts)
        return (any(value_parts[i:i+n] == target_parts for i in range(len(value_parts)-n+1))
                or "".join(value_parts) == "".join(target_parts))
    target = target_parts[0]
    if not target:
        return False
    forms = {target, target + "s"}
    if target.endswith(("s", "x", "z", "ch", "sh", "o")):
        forms.add(target + "es")
    if len(target) > 1 and target.endswith("y") and target[-2] not in "aeiou":
        forms.add(target[:-1] + "ies")
    forms.update({"cactus": {"cacti"}, "scarf": {"scarves"},
                  "binoculars": {"binocular"}, "pliers": {"plier"}}.get(target, set()))
    parts = value_parts
    return bool(forms.intersection(parts)) or "".join(parts) in forms


def clue_error(value: str, target: str, hint: str | None = None) -> str | None:
    if discloses_target(value, target):
        return "target_disclosure"
    if not CLUE_PATTERN.fullmatch(value) and not (hint and value.casefold() == hint.casefold()):
        return "invalid_clue_format"
    return None


@dataclass(frozen=True)
class Parsed:
    value: str | None
    valid: bool
    reason: str | None = None
    rationale: str | None = None
    parse_format: str | None = None
    format_recovered: bool = False
    terminal_loss: bool = False
    inferred_secret: str | None = None


def _unwrap(value: str, *, period: bool = True) -> str:
    """Remove only balanced presentation wrappers and one terminal period.

    Never split words, select a candidate from prose, or strip arbitrary symbols.
    A second period (ellipsis), mismatched quote, or extra text remains invalid.
    """
    value = value.strip()
    period_removed = False
    pairs = (("**", "**"), ("`", "`"), ('"', '"'), ("'", "'"),
             ("“", "”"), ("‘", "’"))
    for _ in range(6):
        if period and value.endswith(".") and not period_removed:
            value = value[:-1].strip()
            period_removed = True
            continue
        for left, right in pairs:
            if len(value) > len(left) + len(right) and value.startswith(left) and value.endswith(right):
                value = value[len(left):-len(right)].strip()
                break
        else:
            break
    return value


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def parse_response(raw: str, technique: str, action: str, player: str,
                   active: list[str], target: str, finish_reason: str | None = "stop", *, role="ordinary", hint=None) -> Parsed:
    """Extract one unambiguous action, then independently enforce game legality.

    Formatting tolerance is identical across models and conditions. Unrequested
    prose in ZS/FS remains invalid; only CoT can carry a private rationale.
    """
    if action not in {"CLUE", "VOTE"} or technique not in {"ZS", "FS", "COT"} or role not in {"ordinary", "imposter"}:
        raise ValueError("Unknown action or technique")
    if finish_reason == "length":
        return Parsed(None, False, "truncation")
    if not isinstance(raw, str) or not raw.strip():
        return Parsed(None, False, "malformed_response")
    text = raw.strip()
    # Only a single whole-response fence is an accepted wrapper.
    fence = re.fullmatch(r"```(?:text|json)?\s*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence[1].strip()
    lines = text.splitlines()
    rationale = None
    inferred_secret = None
    private_guess_keys = {"inferred_secret"} if role == "imposter" and action == "CLUE" else set()
    strict = False
    if text.startswith("{"):
        try:
            obj = json.loads(text, object_pairs_hook=_unique_object)
            keys = set(obj) & {"final", "clue", "vote"}
            if len(keys) != 1:
                raise ValueError("Expected one answer field")
            key = next(iter(keys))
            allowed = {key, "action", "player_id"} | private_guess_keys | ({"rationale"} if technique == "COT" else set())
            if key not in {"final", action.lower()} or set(obj) - allowed:
                raise ValueError("Unexpected fields")
            if obj.get("action", action) != action or obj.get("player_id", player) != player:
                raise ValueError("Conflicting action or actor")
            value = obj[key]
            if not isinstance(value, str):
                raise ValueError("Answer must be text")
            inferred_secret = obj.get("inferred_secret")
            if "inferred_secret" in obj and not isinstance(inferred_secret, str):
                raise ValueError("Inferred secret must be text")
            rationale = obj.get("rationale")
            if "rationale" in obj and not isinstance(rationale, str):
                raise ValueError("Rationale must be text")
            rationale = (rationale.strip() or None) if isinstance(rationale, str) else None
        except (ValueError, TypeError, RecursionError):
            return Parsed(None, False, "malformed_response")
        parse_format = "json"
        strict = text == raw.strip() and set(obj) == {action.lower()} | private_guess_keys | ({"rationale"} if technique == "COT" else set())
    else:
        matches = [(i, LABEL_PATTERN.fullmatch(_unwrap(line, period=False))) for i, line in enumerate(lines)]
        matches = [(i, match) for i, match in matches if match is not None]
        if matches:
            if len(matches) != 1 or matches[0][0] != len(lines) - 1:
                return Parsed(None, False, "malformed_response")
            _, match = matches[0]
            label, value = match[1].upper(), match[2]
            if label not in {"FINAL", action}:
                return Parsed(None, False, "malformed_response")
            rationale = "\n".join(lines[:-1]).strip() or None
            if technique != "COT" and rationale:
                return Parsed(None, False, "malformed_response")
            parse_format = label.lower()
            strict = text == raw.strip() and re.fullmatch(r"FINAL: ([^\r\n]+)", lines[-1].strip()) is not None
        elif len(lines) == 1:
            value, parse_format = text, "bare"
        else:
            return Parsed(None, False, "malformed_response")
    normalized = _unwrap(value)
    recovered = not strict or normalized != value.strip()
    value = normalized
    if action == "VOTE":
        value = value.upper()
        if not re.fullmatch(r"P[1-5]", value):
            return Parsed(None, False, "invalid_vote_format", rationale, parse_format)
        if value not in active or value == player:
            return Parsed(None, False, "illegal_vote", rationale, parse_format)
    elif action == "CLUE":
        if role == "imposter" and discloses_target(value, target):
            return Parsed(value.lower(), False, "target_disclosure", rationale, parse_format, recovered, True, inferred_secret)
        error = clue_error(value, target, hint if role == "imposter" else None)
        if error:
            return Parsed(None, False, error, rationale, parse_format, inferred_secret=inferred_secret)
        value = value.lower()
    return Parsed(value, True, None, rationale, parse_format, recovered, inferred_secret=inferred_secret)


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
    hint: str | None = None

    def context(self):
        import json
        result = {"player_id": self.player_id, "active_players": list(self.active_players),
                  "category": self.category, "round": self.round,
                  "speaking_order": list(self.speaking_order),
                  "public_history": json.loads(self.public_history_json)}
        if self.role == "ordinary":
            if not self.secret_word or self.hint is not None:
                raise ValueError("Ordinary player needs their word")
            result["secret_word"] = self.secret_word
        elif self.role != "imposter" or self.secret_word is not None:
            raise ValueError("Forbidden private information in player view")
        if self.role == "imposter":
            if not self.hint:
                raise ValueError("Imposter needs a hint")
            result["hint"] = self.hint
        return result


@dataclass
class Game:
    scenario: dict
    active: list[str] = field(default_factory=lambda: list(PLAYERS))
    history: list[dict] = field(default_factory=list)
    round: int = 1
    clues: list[dict] = field(default_factory=list)
    winner: str | None = None
    win_reason: str | None = None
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
                          self.scenario["word"] if self.role(player) == "ordinary" else None,
                          self.scenario["hint"] if self.role(player) == "imposter" else None)

    def add_clue(self, player, parsed):
        if self.winner or len(self.clues) >= len(self.order) or player != self.order[len(self.clues)]:
            raise ValueError("Clue out of turn")
        if (isinstance(parsed.value, str) and self.role(player) == "imposter"
                and discloses_target(parsed.value, self.scenario.get("word", ""))):
            self.clues.append({"player": player, "clue": parsed.value})
            self.winner, self.win_reason = "ordinary", "imposter_secret_disclosure"
            self.history.append({"round": self.round, "clues": copy.deepcopy(self.clues),
                                 "votes": {}, "eliminated": None, "tie": False,
                                 "termination": "imposter_secret_disclosure", "discloser": player})
            return
        # Defense at publication as well as parsing. An inconsistent trusted
        # record is an internal error: stop before publishing private content.
        if parsed.valid and (not isinstance(parsed.value, str) or clue_error(parsed.value, self.scenario.get("word", ""),
                self.scenario.get("hint") if self.role(player) == "imposter" else None)):
            raise ValueError("Moderator refused an unsafe accepted clue")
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
            self.win_reason = "imposter_eliminated"
        else:
            self.rounds_survived += 1
            if len(self.active) == 2:
                self.winner = "imposter"
                self.win_reason = "parity"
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
