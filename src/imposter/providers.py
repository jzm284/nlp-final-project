"""Read-only endpoint discovery; no paid completions or account changes."""
import json
from pathlib import Path

from .conditions import MODELS
from .inference import BASE_URL, validate_config
from .runner import protocol_hash
from .storage import atomic_json, now
from .trials import load_banks


async def discover():
    import httpx
    async with httpx.AsyncClient(timeout=30) as client:
        result = {"retrieved_at": now(), "models": {}}
        for size, model in MODELS.items():
            response = await client.get(f"{BASE_URL}/models/{model}/endpoints")
            response.raise_for_status()
            data = response.json()["data"]
            if data["id"] != model:
                raise ValueError("Unexpected endpoint model")
            result["models"][size] = data
        return result


def endpoint_issues(endpoint, model, output_cap):
    """Shared discovery/pinning eligibility policy; unknown status fails closed.

    The public endpoint schema exposes numeric status but does not document all
    negative codes. Preserve raw values rather than inventing their meaning.
    """
    issues = []
    status = endpoint.get("status")
    if type(status) is not int or status != 0:
        issues.append(f"status={status!r}; this experiment requires explicit integer status=0 "
                      "(listing an endpoint does not establish pin eligibility). Refresh metadata and retry when status is 0")
    if endpoint.get("model_id") != model:
        issues.append(f"model_id={endpoint.get('model_id')!r}; expected {model!r}")
    if not isinstance(endpoint.get("provider_name"), str) or not endpoint["provider_name"].strip():
        issues.append("missing or invalid provider_name")
    parameters = endpoint.get("supported_parameters")
    if not isinstance(parameters, list) or not all(isinstance(p, str) for p in parameters):
        issues.append("supported_parameters must be a list of parameter names")
    else:
        missing = {"temperature", "top_p", "max_tokens", "response_format"} - set(parameters)
        if missing:
            issues.append(f"missing required sampling parameters: {', '.join(sorted(missing))}")
    cap = endpoint.get("max_completion_tokens")
    if cap is not None and (type(cap) is not int or cap < output_cap):
        issues.append(f"max_completion_tokens={cap!r}; need at least {output_cap}")
    import math
    prices = endpoint.get("pricing")
    if not isinstance(prices, dict):
        issues.append("missing or invalid pricing object")
    else:
        for key in ("prompt", "completion", "request", "internal_reasoning", "web_search"):
            raw = prices.get(key) if key in {"prompt", "completion"} else prices.get(key, 0)
            try:
                value = float(raw)
                if not math.isfinite(value) or value < 0:
                    raise ValueError
            except (ValueError, TypeError):
                issues.append(f"invalid pricing.{key}={raw!r}")
                continue
            if key not in {"prompt", "completion"} and value:
                issues.append(f"non-token pricing.{key}={raw!r} requires an accounting extension")
    return issues


def endpoint_summary(endpoint, model, output_cap):
    issues = endpoint_issues(endpoint, model, output_cap)
    return {"tag": endpoint.get("tag"), "provider": endpoint.get("provider_name"),
            "model_id": endpoint.get("model_id"), "status": endpoint.get("status"),
            "quantization": endpoint.get("quantization"), "pricing": endpoint.get("pricing"),
            "supported_parameters": endpoint.get("supported_parameters"),
            "max_completion_tokens": endpoint.get("max_completion_tokens"),
            "eligible_for_pinning": not issues, "validation_issues": issues}


def pin(config, endpoints, size, slug):
    label = f"{size} model {MODELS[size]!r}, endpoint {slug!r}"
    try:
        inventory = endpoints["models"][size]["endpoints"]
        if not isinstance(inventory, list) or not all(isinstance(e, dict) for e in inventory):
            raise TypeError
    except (KeyError, TypeError):
        raise ValueError(f"Cannot pin {label}: invalid models/{size}/endpoints inventory") from None
    matches = [e for e in inventory if e.get("tag") == slug]
    if len(matches) != 1:
        raise ValueError(f"Cannot pin {label}: expected an exact, unique tag; found {len(matches)} matches")
    e = matches[0]
    issues = endpoint_issues(e, MODELS[size], max(config["max_tokens"], config["cot_max_tokens"]))
    if issues:
        raise ValueError(f"Cannot pin {label}, provider {e.get('provider_name')!r} "
                         f"(metadata retrieved_at={endpoints.get('retrieved_at')!r}): " + "; ".join(issues))
    config.setdefault("routes", {})[size] = {"model": MODELS[size], "provider_slug": slug,
        "provider_name": e["provider_name"], "quantization": e.get("quantization") or "unknown",
        "input_usd_per_million": float(e["pricing"]["prompt"]) * 1e6,
        "output_usd_per_million": float(e["pricing"]["completion"]) * 1e6,
        "verified_at": endpoints["retrieved_at"], "endpoint_metadata": e}
    return config


def freeze(config, reviewed, games=100, conditions=None):
    if not reviewed:
        raise ValueError("Review the word bank, demos, prompts, rules, provider/precision/prices, budget and sample size; then pass --reviewed")
    validate_config(config, live=True)
    words, demos = load_banks(config["words"], config["demonstrations"])
    from .conditions import CONDITIONS
    from .trials import make_schedule
    make_schedule(words, "evaluation", games, config["seed"])
    return {"protocol_hash": protocol_hash(config, words, demos), "author_reviewed": True,
            "games_per_condition": games, "conditions": conditions or [f"C{i}" for i in range(1, 13)],
            "created_at": now(), "note": "Review receipt, not evidence of pilot success or course approval"}
