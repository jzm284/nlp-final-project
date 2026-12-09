"""Operational pacing, independent of game state and frozen prompts."""
import asyncio
import math
import time

DEFAULTS = {"max_concurrency": 12, "min_interval_seconds": 0.1,
            "rate_limit_cooldown_seconds": 60.0, "max_cooldown_seconds": 300.0,
            "max_interval_seconds": 10.0}


def validate(settings):
    if set(settings) != set(DEFAULTS):
        raise ValueError("Unexpected transport settings")
    if type(settings['max_concurrency']) is not int or settings['max_concurrency'] < 1:
        raise ValueError("Transport max_concurrency must be a positive integer")
    for key in set(DEFAULTS) - {'max_concurrency'}:
        if not isinstance(settings[key], (int, float)) or not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"Invalid transport {key}")
    if settings['max_interval_seconds'] < settings['min_interval_seconds'] or settings['max_cooldown_seconds'] < settings['rate_limit_cooldown_seconds']:
        raise ValueError("Transport caps must exceed initial settings")


class Pacer:
    """One start queue, with independently timed rate-limit domains."""
    def __init__(self, settings, halted, state=None, clock=time.monotonic, wall=time.time):
        validate(settings)
        self.settings, self.halted, self.clock, self.wall = settings, halted, clock, wall
        self.lock = asyncio.Lock()
        self.next_start = 0.0
        self.domains = {}
        state = state or {}
        if "domains" in state:
            for name, item in state["domains"].items():
                self.domains[name] = {"deadline": clock() + max(0, item.get("cooldown_until_unix", 0) - wall()),
                                      "interval": max(settings["min_interval_seconds"], item.get("interval_seconds", settings["min_interval_seconds"])),
                                      "strikes": item.get("rate_limit_count", 0)}
        elif state:  # Preserve a legacy global deadline during migration.
            self.domains["global"] = {"deadline": clock() + max(0, state.get("cooldown_until_unix", 0) - wall()),
                                      "interval": max(settings["min_interval_seconds"], state.get("interval_seconds", settings["min_interval_seconds"])),
                                      "strikes": state.get("rate_limit_count", 0)}

    def _domain(self, name):
        return self.domains.setdefault(name, {"deadline": 0.0,
            "interval": self.settings["min_interval_seconds"], "strikes": 0})

    def remaining(self):
        return {name: round(max(0, d["deadline"] - self.clock()), 1)
                for name, d in self.domains.items() if d["deadline"] > self.clock()}

    async def wait(self, model=None):
        name = f"model:{model}" if model else "global"
        while True:
            if self.halted.is_set():
                raise RuntimeError("Transport scheduling halted")
            async with self.lock:
                domains = [self._domain("global"), self._domain(name)]
                delay = max(*(d["deadline"] for d in domains), self.next_start) - self.clock()
                if delay <= 0:
                    self.next_start = self.clock() + max(d["interval"] for d in domains)
                    return
            try:
                await asyncio.wait_for(self.halted.wait(), timeout=min(delay, 1.0))
            except asyncio.TimeoutError:
                pass

    def rate_limited(self, retry_after, *, scope="global", model=None, reason="429"):
        name = f"model:{model}" if scope == "model" and model else "global"
        d = self._domain(name)
        d["strikes"] += 1
        d["interval"] = min(self.settings["max_interval_seconds"], d["interval"] * 2)
        local = min(self.settings["max_cooldown_seconds"], 2 ** min(d["strikes"] - 1, 20))
        # The local cooldown is bounded; an explicit provider wait is not.
        d["deadline"] = max(d["deadline"], self.clock() + max(retry_after or 0, local))
        return {"scope": name, "reason": reason, "cooldown_seconds": round(max(0, d["deadline"] - self.clock()), 1),
                "rate_limit_count": d["strikes"], "interval_seconds": d["interval"],
                "cooldown_until_unix": self.wall() + max(0, d["deadline"] - self.clock())}

    def success(self, model):
        changed = False
        for name in ("global", f"model:{model}"):
            d = self.domains.get(name)
            if d and d["strikes"] and d["deadline"] <= self.clock():
                d["strikes"] -= 1
                d["interval"] = max(self.settings["min_interval_seconds"], d["interval"] / 2)
                changed = True
        return changed

    def state(self):
        return {"version": 2, "domains": {name: {"cooldown_until_unix": self.wall() + max(0, d["deadline"] - self.clock()),
            "interval_seconds": d["interval"], "rate_limit_count": d["strikes"]} for name, d in self.domains.items()}}
