"""One process, one synchronous append writer. Each record is fsynced before return."""
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    # A partial final line is not a committed record. Writer repairs it under lock.
    return [json.loads(line) for line in raw.splitlines(keepends=True) if line.endswith(b"\n") and line.strip()]


class Store:
    def __init__(self, directory):
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = (self.path / ".lock").open("a+")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise ValueError("Another process holds this run lock") from None
        for path in self.path.glob("*.jsonl"):
            with path.open("rb+") as f:
                raw = f.read()
                if raw and not raw.endswith(b"\n"):
                    f.truncate(raw.rfind(b"\n") + 1)
                    f.flush()
                    os.fsync(f.fileno())
        self.actions = self._index("actions.jsonl", "action_id")
        self.validations = self._index("validations.jsonl", "validation_id")
        self.games = self._index("games.jsonl", "game_id")
        self.attempts = self.read("attempts.jsonl")

    def _index(self, file, key):
        rows = self.read(file)
        result = {r[key]: r for r in rows}
        if len(rows) != len(result):
            raise ValueError(f"Duplicate IDs in {file}; audit before resuming")
        return result

    def read(self, file):
        return read_jsonl(self.path / file)

    def append(self, file, record):
        if file == "validations.jsonl" and record["validation_id"] in self.validations:
            raise ValueError("Duplicate validation")
        if file == "actions.jsonl" and record["action_id"] in self.actions:
            raise ValueError("Duplicate action")
        if file == "games.jsonl" and record["game_id"] in self.games:
            raise ValueError("Duplicate completed game")
        line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
        with (self.path / file).open("a") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        if file == "actions.jsonl":
            self.actions[record["action_id"]] = record
        if file == "validations.jsonl":
            self.validations[record["validation_id"]] = record
        if file == "games.jsonl":
            self.games[record["game_id"]] = record
        if file == "attempts.jsonl":
            self.attempts.append(record)

    def close(self):
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.lock.close()


def accounting(attempts):
    starts = {r["attempt_id"]: r for r in attempts if r["event"] == "start"}
    ends = {r["attempt_id"]: r for r in attempts if r["event"] == "end"}
    actual = estimated = uncertain = 0.0
    missing = 0
    for aid, start in starts.items():
        end = ends.get(aid, {})
        response = end.get("response") or {}
        if response.get("actual_cost_usd") is not None:
            actual += response["actual_cost_usd"]
        elif response.get("estimated_cost_usd") is not None:
            estimated += response["estimated_cost_usd"]
        else:
            # Error/timeout/no durable response: retain full reservation, never assume free.
            uncertain += start["reservation_usd"]
            missing += 1
    return {"actual_cost_usd": actual, "estimated_cost_usd": estimated,
            "uncertain_cost_reserve_usd": uncertain, "cost_unavailable_attempts": missing,
            "guard_spend_usd": actual + estimated + uncertain, "requests": len(starts)}
