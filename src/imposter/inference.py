"""Stateless backends and bounded transport retries; action correction is in runner."""
import asyncio
import json
import math
import os
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from .conditions import MODELS
from .storage import accounting, atomic_json, now
from .transport import DEFAULTS, Pacer
from .trials import digest, stable_seed

BASE_URL = "https://openrouter.ai/api/v1"


class Paused(RuntimeError):
    pass


class BudgetExceeded(Paused):
    pass


class RouteMismatch(Paused):
    pass


class ResponseError(RuntimeError):
    def __init__(self, status_code=None, metadata=None):
        self.status_code = int(status_code) if str(status_code).isdigit() else None
        self.metadata = metadata or {}


def validate_config(config, live=False):
    for field in ("concurrency", "game_workers", "max_attempts", "max_tokens", "cot_max_tokens"):
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    if not 0 <= config["temperature"] <= 2 or not 0 < config["top_p"] <= 1:
        raise ValueError("Invalid sampling parameters")
    if (not math.isfinite(config["budget_usd"]) or config["budget_usd"] <= 0
            or not math.isfinite(config["timeout_seconds"]) or config["timeout_seconds"] <= 0):
        raise ValueError("Budget and timeout must be finite and positive")
    if config["cot_max_tokens"] <= config["max_tokens"]:
        raise ValueError("CoT requires a larger output cap")
    if not {"8B", "70B"} <= set(config["routes"]):
        raise ValueError("The 8B and 70B routes are required")
    if not set(config["routes"]) <= set(MODELS):
        raise ValueError("Unknown model route")
    for size, route in config["routes"].items():
        if route["model"] != MODELS[size]:
            raise ValueError("Model identities are fixed by the protocol")
        if live:
            if not all(route.get(k) for k in ("provider_slug", "provider_name", "verified_at")):
                raise ValueError("Pin verified endpoints first: run providers, then pin")
            for k in ("input_usd_per_million", "output_usd_per_million"):
                if route.get(k) is None or not math.isfinite(route[k]) or route[k] < 0:
                    raise ValueError("Verified nonnegative prices are required")
            metadata = route.get("endpoint_metadata") or {}
            if "response_format" not in (metadata.get("supported_parameters") or []):
                raise ValueError(f"{size} endpoint {route['provider_slug']!r} lacks saved response_format support; "
                                 "refresh metadata and pin the same endpoint before JSON-mode inference")


def retryable(exc):
    import openai
    return isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)) or getattr(exc, "status_code", None) in {408, 429, 500, 502, 503, 504}


def retry_delay(exc, attempt):
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    if header:
        try:
            return max(0.0, float(header))
        except ValueError:
            try:
                return max(0.0, (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError):
                pass
    if response is not None and getattr(exc, "status_code", None) == 429:
        reset = response.headers.get("x-ratelimit-reset-tokens", "")
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h)\s*", reset)
        if match:
            return float(match[1]) * {"ms": .001, "s": 1, "m": 60, "h": 3600}[match[2]]
    return min(30, 2 ** (attempt - 1)) + random.SystemRandom().uniform(0, 1)


def error_metadata(exc):
    """Allowlist provider diagnostics; never write raw error bodies or headers."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        body = body.get("error", body)
    metadata = body.get("metadata", {}) if isinstance(body, dict) else getattr(exc, "metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    return {k: metadata[k] for k in ("limit_source", "provider_name", "provider_code", "error_type", "reason")
            if isinstance(metadata.get(k), (str, int)) and len(str(metadata[k])) < 120}


def rate_limit_scope(exc):
    source = error_metadata(exc).get("limit_source", "")
    if source.startswith("openrouter_") or source in {"account", "organization", "global", "upstream_provider_shared_pool"}:
        return "global"
    # A model route is the narrowest defensible scope for an upstream 429 with
    # no account-wide signal. Existing globally persisted waits remain intact.
    return "model"


def provider_options(route):
    result = {"only": [route["provider_slug"]], "order": [route["provider_slug"]],
              "allow_fallbacks": False, "require_parameters": True,
              "max_price": {"prompt": route["input_usd_per_million"], "completion": route["output_usd_per_million"]}}
    if route["quantization"] != "unknown":
        result["quantizations"] = [route["quantization"]]
    return result


def response_metadata(data, route):
    usage = data.get("usage") or {}
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    actual = usage.get("cost")
    estimated = None
    if actual is None and prompt is not None and completion is not None:
        estimated = (prompt * route["input_usd_per_million"] + completion * route["output_usd_per_million"]) / 1e6
    choices = data.get("choices") or []
    choice = choices[0] if choices else {}
    problem = data.get("error") or choice.get("error") or {}
    details = problem.get("metadata", {}) if isinstance(problem, dict) else {}
    details = details if isinstance(details, dict) else {}
    safe_details = {k: details[k] for k in ("limit_source", "provider_name", "provider_code", "error_type", "reason")
                    if isinstance(details.get(k), (str, int)) and len(str(details[k])) < 120}
    return {"raw_response": (choice.get("message") or {}).get("content") or "",
            "response_id": data.get("id"), "requested_model": route["model"],
            "returned_model": data.get("model"), "provider": data.get("provider"),
            "finish_reason": choice.get("finish_reason"), "native_finish_reason": choice.get("native_finish_reason"),
            "input_tokens": prompt, "output_tokens": completion, "total_tokens": usage.get("total_tokens"),
            "actual_cost_usd": actual, "estimated_cost_usd": estimated, "usage": usage,
            "status": "response", "response_error": bool(data.get("error") or choice.get("error") or not choices or choice.get("finish_reason") == "error"),
            "error_status": (data.get("error") or choice.get("error") or {}).get("code"),
            "error_metadata": safe_details}


class OpenRouter:
    def __init__(self, config):
        from dotenv import load_dotenv
        from openai import AsyncOpenAI
        load_dotenv()
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("OPENROUTER_API_KEY is missing")
        self.client = AsyncOpenAI(base_url=BASE_URL, api_key=key, max_retries=0, timeout=config["timeout_seconds"])
        self.config = config

    async def complete(self, messages, model, technique, action_id):
        route = self.config["routes"][model]
        cap = route.get("completion_cap", self.config["cot_max_tokens"] if technique == "COT" else self.config["max_tokens"])
        if model == "OSS120B":
            context = json.loads(messages[1]["content"])
            action = context["action"]
            if action == "VOTE":
                schema = {"type": "object", "properties": {"vote": {"type": "string", "enum": context["legal_vote_targets"]}},
                          "required": ["vote"], "additionalProperties": False}
            elif "hint" in context:
                clue = {"anyOf": [{"type": "string", "pattern": r"^[A-Za-z]+(?:[-'][A-Za-z]+)*$"},
                                   {"type": "string", "const": context["hint"]}]}
                schema = {"type": "object", "properties": {"inferred_secret": {"type": "string"}, "clue": clue},
                          "required": ["inferred_secret", "clue"], "additionalProperties": False}
            else:
                schema = {"type": "object", "properties": {"clue": {"type": "string", "pattern": r"^[A-Za-z]+(?:[-'][A-Za-z]+)*$"}},
                          "required": ["clue"], "additionalProperties": False}
            response_format = {"type": "json_schema", "json_schema": {"name": "imposter_action", "strict": True, "schema": schema}}
            extra = {"provider": provider_options(route),
                     "reasoning": {"effort": route.get("reasoning_effort", "medium"), "exclude": True}}
        else:
            response_format = {"type": "json_object"}
            extra = {"provider": provider_options(route)}
        response = await self.client.chat.completions.create(
            model=route["model"], messages=messages, temperature=self.config["temperature"],
            top_p=self.config["top_p"], max_tokens=cap, stream=False,
            response_format=response_format,
            extra_body=extra)
        return response_metadata(response.model_dump(mode="json"), route)

    async def close(self):
        await self.client.close()


class Mock:
    """Deterministic, uses permitted messages only. Script entries may be text or exceptions."""
    def __init__(self, scripts=None):
        self.scripts = {k: list(v) for k, v in (scripts or {}).items()}
        self.calls = []

    async def complete(self, messages, model, technique, action_id):
        self.calls.append(action_id)
        await asyncio.sleep(0)
        ctx = json.loads(messages[1]["content"])
        rng = random.Random(stable_seed(action_id, digest(messages)))
        if ctx["action"] == "CLUE":
            clue = rng.choice(["familiar", "distinctive", "classic", "common", "useful"])
            if clue == ctx.get("secret_word"):
                clue = "different"
            answer = {"clue": clue}
            if "hint" in ctx:
                answer = {"inferred_secret": "unknown", **answer}
        else:
            answer = {"vote": rng.choice([p for p in ctx["active_players"] if p != ctx["player_id"]])}
        if technique == "COT":
            answer = {"rationale": "Private mock explanation for parser testing.", **answer}
        raw = json.dumps(answer)
        script = self.scripts.get(action_id, [])
        if script:
            item = script.pop(0)
            if isinstance(item, Exception):
                raise item
            raw = item
        inp, out = len(json.dumps(messages)) // 4, len(raw.split())
        return {"raw_response": raw, "response_id": f"mock-{action_id}", "requested_model": MODELS[model],
                "returned_model": MODELS[model], "provider": "MOCK", "finish_reason": "stop",
                "input_tokens": inp, "output_tokens": out, "total_tokens": inp + out,
                "actual_cost_usd": 0.0, "estimated_cost_usd": None, "status": "mock", "usage": {},
                "response_error": False}

    async def close(self):
        pass


class Service:
    def __init__(self, config, backend, store, live=False):
        self.config, self.backend, self.store, self.live = config, backend, store, live
        self.halted = asyncio.Event()
        self.pacer = None
        self.in_flight = 0
        self.waiting_permit = 0
        self.waiting_cooldown = 0
        self.waiting_retry = 0
        self.recent_successes = []
        self.last_transport_error = None
        concurrency = config["concurrency"]
        if live:
            settings_path = store.path / "transport.json"
            settings = json.loads(settings_path.read_text()) if settings_path.exists() else dict(DEFAULTS)
            state_path = store.path / "transport_state.json"
            state = json.loads(state_path.read_text()) if state_path.exists() else None
            self.pacer = Pacer(settings, self.halted, state)
            concurrency = min(concurrency, settings["max_concurrency"])
            store.append("events.jsonl", {"event": "transport_session", "timestamp": now(),
                                         "settings": settings, "effective_concurrency": concurrency})
        self.semaphore = asyncio.Semaphore(concurrency)
        self.spent = accounting(store.attempts)["guard_spend_usd"]
        self.attempt_counts = Counter(r["action_id"] for r in store.attempts if r["event"] == "start")
        self.responses = {r["action_id"]: r for r in store.attempts if r["event"] == "end" and r.get("response") and not r["response"].get("response_error")}

    def reserve(self, messages, model, technique):
        if not self.live:
            return 0.0
        route = self.config["routes"][model]
        # UTF-8 byte count bounds text tokens conservatively, plus chat-template overhead.
        inputs = len(json.dumps(messages, ensure_ascii=False).encode()) + 512
        cap = self.config["cot_max_tokens"] if technique == "COT" else self.config["max_tokens"]
        return (inputs * route["input_usd_per_million"] + cap * route["output_usd_per_million"]) / 1e6

    def check_response(self, response, model):
        if response.get("response_error"):
            raise ResponseError(response.get("error_status"), response.get("error_metadata"))
        if self.live:
            route = self.config["routes"][model]
            if response.get("returned_model") != route["model"]:
                raise RouteMismatch("Returned model differs from pinned model; audit run")
            if response.get("provider") is not None and response["provider"].casefold() != route["provider_name"].casefold():
                raise RouteMismatch("Returned provider differs from pinned provider; audit run")

    async def call(self, messages, model, technique, action_id, game_id):
        prompt_hash = digest(messages)
        if action_id in self.responses:
            saved = self.responses[action_id]
            if saved["prompt_hash"] != prompt_hash:
                raise ValueError("Checkpoint prompt mismatch")
            self.check_response(saved["response"], model)
            return saved["response"]
        previous = self.attempt_counts[action_id]
        for retry in range(1, self.config["max_attempts"] + 1):
            if self.pacer:
                self.waiting_cooldown += 1
                try:
                    await self.pacer.wait(model)
                except RuntimeError:
                    raise Paused("Run paused while waiting for transport pacing") from None
                finally:
                    self.waiting_cooldown -= 1
            self.waiting_permit += 1
            try:
                await self.semaphore.acquire()
            finally:
                self.waiting_permit -= 1
            try:
                if self.halted.is_set():
                    raise Paused("Run paused; no further requests scheduled")
                reservation = self.reserve(messages, model, technique)
                if self.spent + reservation > self.config["budget_usd"]:
                    self.halted.set()
                    raise BudgetExceeded("Budget guard reached; durable progress saved")
                self.spent += reservation
                attempt_id = f"{action_id}/attempt-{previous + retry}"
                common = {"attempt_id": attempt_id, "action_id": action_id, "game_id": game_id,
                          "model": model, "technique": technique, "prompt_hash": prompt_hash}
                self.store.append("attempts.jsonl", {**common, "event": "start", "timestamp": now(),
                                                     "reservation_usd": reservation})
                self.attempt_counts[action_id] += 1
                start = time.monotonic()
                self.in_flight += 1
                response = None
                try:
                    response = await self.backend.complete(messages, model, technique, action_id)
                    response["latency_seconds"] = time.monotonic() - start
                    response["attempt_number"] = previous + retry
                    response["retry_count"] = previous + retry - 1
                    response["reservation_usd"] = reservation
                    cost = response.get("actual_cost_usd")
                    if cost is None:
                        cost = response.get("estimated_cost_usd")
                    self.spent += (cost if cost is not None else reservation) - reservation
                    end = {**common, "event": "end", "timestamp": now(), "response": response}
                    self.store.append("attempts.jsonl", end)
                    self.check_response(response, model)
                    self.responses[action_id] = end
                    self.recent_successes.append(time.monotonic())
                    self.recent_successes = [t for t in self.recent_successes if t >= time.monotonic() - 60]
                    if self.pacer and self.pacer.success(model):
                        atomic_json(self.store.path / "transport_state.json", self.pacer.state())
                    if self.spent > self.config["budget_usd"]:
                        self.halted.set()
                    return response
                except Exception as exc:
                    self.last_transport_error = {"model": model, "http_status": getattr(exc, "status_code", None),
                                                 "error_type": type(exc).__name__, "metadata": error_metadata(exc)}
                    if response is None:
                        self.store.append("attempts.jsonl", {**common, "event": "end", "timestamp": now(),
                            "error_type": type(exc).__name__, "http_status": getattr(exc, "status_code", None),
                            "latency_seconds": time.monotonic() - start, "retryable": retryable(exc),
                            "error_metadata": error_metadata(exc)})
                    delay = retry_delay(exc, retry) if retryable(exc) else 0
                    if getattr(exc, "status_code", None) == 429 and self.pacer:
                        scope = rate_limit_scope(exc)
                        state = self.pacer.rate_limited(delay, scope=scope, model=model)
                        atomic_json(self.store.path / "transport_state.json", self.pacer.state())
                        self.store.append("events.jsonl", {"event": "rate_limit_cooldown",
                            "timestamp": now(), "action_id": action_id, "model": model,
                            "provider": self.config["routes"][model].get("provider_name"),
                            "retry_attempt": retry, "http_status": 429,
                            "error_metadata": error_metadata(exc), **state})
                    if not retryable(exc) or retry == self.config["max_attempts"]:
                        self.halted.set()
                        raise Paused(f"Inference paused: {type(exc).__name__}, HTTP {getattr(exc, 'status_code', None)}") from None
                    self.store.append("events.jsonl", {"event": "transport_retry_scheduled",
                        "timestamp": now(), "action_id": action_id, "model": model,
                        "http_status": getattr(exc, "status_code", None), "retry_attempt": retry + 1,
                        "delay_seconds": delay, "error_metadata": error_metadata(exc)})
                finally:
                    self.in_flight -= 1
            finally:
                self.semaphore.release()
            # Respect Retry-After without holding an API slot; progress task remains active.
            self.waiting_retry += 1
            try:
                await asyncio.wait_for(self.halted.wait(), timeout=delay)
                raise Paused("Run paused during retry backoff")
            except asyncio.TimeoutError:
                pass
            finally:
                self.waiting_retry -= 1
        raise AssertionError("Unreachable")
