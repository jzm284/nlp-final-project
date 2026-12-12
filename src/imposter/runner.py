import asyncio
import hashlib
import importlib.metadata
import json
import re
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .conditions import CONDITIONS
from .game import PARSER_VERSION, Game, Parsed, parse_response
from .inference import Mock, OpenRouter, Paused, Service, validate_config
from .prompts import PROMPT_VERSION, build_prompt
from .storage import Store, accounting, atomic_json, now
from .trials import digest, execution_order, load_banks, make_schedule


def code_hash():
    return digest({p.name: p.read_text() for p in sorted(Path(__file__).parent.glob("*.py"))})


def protocol_hash(config, words, demos, *, frozen_code_hash=None):
    return digest({"config": config, "words": words, "demonstrations": demos, "code": frozen_code_hash or code_hash(),
                   "conditions": [c.to_dict() for c in CONDITIONS.values()]})


def approved_transport_migration(manifest):
    """Exact old-to-new code attestation for the one interrupted run.

    The old code hash stays part of its original protocol hash. The current
    complete source hash must match an explicit, reviewed infrastructure patch.
    """
    path = Path(__file__).parents[2] / "configs" / "groq-json-main-transport-compatibility.json"
    if not path.is_file():
        return False
    receipt = json.loads(path.read_text())
    freeze = Path(__file__).parents[2] / "configs" / "groq-json-frozen.json"
    return (manifest["run_id"] == receipt["run_id"] == "groq-json-main"
            and manifest["code_hash"] == receipt["original_code_hash"]
            and code_hash() == receipt["approved_code_hash"]
            and manifest["protocol_hash"] == receipt["original_protocol_hash"]
            and hashlib.sha256(freeze.read_bytes()).hexdigest() == receipt["frozen_receipt_sha256"])


def versions():
    packages = {}
    for name in ("imposter-experiments", "openai", "httpx", "python-dotenv", "numpy", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "unavailable"
    import platform
    packages["python"] = platform.python_version()
    return packages


def prepare(store, run_id, config, split, games, conditions, live, resume=False, freeze=None):
    path = store.path / "manifest.json"
    if resume:
        if not path.exists():
            raise ValueError("No manifest to resume")
        manifest = json.loads(path.read_text())
        if manifest["mode"] != ("live" if live else "mock"):
            raise ValueError("Cannot mix live and mock results")
        if ((manifest["code_hash"] != code_hash() and not approved_transport_migration(manifest))
                or manifest["package_versions"] != versions()):
            raise ValueError("Code or dependencies changed; restore original environment or create a new run")
        config = manifest["config"]
        demos = json.loads((store.path / "demonstrations.json").read_text())
        words = json.loads((store.path / "words.json").read_text())
        schedule = store.read("schedule.jsonl")
        if protocol_hash(config, words, demos, frozen_code_hash=manifest["code_hash"]) != manifest["protocol_hash"] or digest(schedule) != manifest["schedule_hash"]:
            raise ValueError("Frozen run files changed")
        validate_config(config, live)
        return manifest, schedule, demos
    if path.exists() or store.actions or store.attempts or store.games or store.read("schedule.jsonl"):
        raise ValueError("Run already exists; use --resume or a new --run-id")
    validate_config(config, live)
    required_models = {model for cid in conditions for model in
                       (CONDITIONS[cid].imposter_model, CONDITIONS[cid].ordinary_model)}
    if not required_models <= set(config["routes"]):
        raise ValueError("Missing a configured model route required by selected conditions")
    words, demos = load_banks(config["words"], config["demonstrations"])
    schedule = make_schedule(words, split, games, config["seed"], **(
        {"pilot_categories": config["pilot_categories"]} if "pilot_categories" in config else {}))
    fingerprint = protocol_hash(config, words, demos)
    receipt = None
    if live and split == "evaluation":
        if not freeze:
            raise ValueError("Evaluation needs --freeze receipt.json after author review; use pilot first")
        receipt = json.loads(Path(freeze).read_text())
        if receipt.get("protocol_hash") != fingerprint or not receipt.get("author_reviewed"):
            raise ValueError("Review receipt does not match current protocol/config/data")
        if receipt.get("games_per_condition") != games or set(receipt.get("conditions", [])) != set(conditions):
            raise ValueError("Sample size or condition subset differs from reviewed collection plan")
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git = None
    manifest = {"run_id": run_id, "created_at": now(), "mode": "live" if live else "mock", "split": split,
                "games_per_condition": games, "conditions": [CONDITIONS[c].to_dict() for c in conditions],
                "config": config, "config_hash": digest(config), "code_hash": code_hash(),
                "prompt_hash": digest(Path(__file__).with_name("prompts.py").read_text()),
                "parser_version": PARSER_VERSION, "prompt_version": PROMPT_VERSION,
                "response_format": {"type": "json_object"}, "max_action_corrections": 1,
                "sampling_rule": "Uniform category, then uniform pair within split, with replacement; matched across conditions",
                "guess_rule": "Imposter disclosure of the secret on a clue turn immediately loses, without correction",
                "word_bank_hash": digest(words), "demonstrations_hash": digest(demos),
                "protocol_hash": fingerprint, "schedule_hash": digest(schedule), "git_commit": git,
                "package_versions": versions(), "review_receipt": receipt,
                "cost_guard": "Best effort; ambiguous requests retain maximum reservations. Use a provider key limit.",
                "remote_determinism": False}
    atomic_json(store.path / "words.json", words)
    atomic_json(store.path / "demonstrations.json", demos)
    for s in schedule:
        store.append("schedule.jsonl", s)
    atomic_json(path, manifest)
    return manifest, schedule, demos


def sum_known(rows, key):
    values = [r.get(key) for r in rows if r.get(key) is not None]
    return sum(values) if values else None


def game_summary(game, rows, game_id, condition, duration):
    ordinary_votes = [r for r in rows if r["role"] == "ordinary" and r["action"] == "VOTE"]
    imposter = game.scenario["imposter_id"]
    round_stats = []
    for r in range(1, game.round + 1):
        votes = [a for a in ordinary_votes if a["round"] == r]
        round_stats.append({"round": r, "correct_votes": sum(a["value"] == imposter for a in votes),
                            "vote_opportunities": len(votes), "valid_votes": sum(a["valid"] for a in votes)})
    return {"game_id": game_id, "condition": condition, "scenario_id": game.scenario["scenario_id"],
            "word_id": game.scenario["word_id"], "category": game.scenario["category"],
            "word": game.scenario["word"], "hint": game.scenario["hint"], "imposter_id": imposter,
            "initial_imposter_position": game.scenario["initial_imposter_position"],
            "winner": game.winner, "win_reason": game.win_reason,
            "rounds_played": game.round, "rounds_survived": game.rounds_survived,
            "correct_votes": sum(a["value"] == imposter for a in ordinary_votes),
            "vote_opportunities": len(ordinary_votes), "valid_votes": sum(a["valid"] for a in ordinary_votes),
            "first_round_correct": round_stats[0]["correct_votes"],
            "first_round_opportunities": round_stats[0]["vote_opportunities"],
            "invalid_clues": sum(not a["valid"] and a["action"] == "CLUE" for a in rows),
            "invalid_votes": sum(not a["valid"] and a["action"] == "VOTE" for a in rows),
            "initial_invalid_actions": sum(not a["initial_valid"] for a in rows),
            "correction_attempts": sum(a["correction_attempted"] for a in rows),
            "correction_successes": sum(a["correction_succeeded"] for a in rows),
            "validation_attempts": sum(a["validation_attempt_count"] for a in rows),
            "initial_target_disclosures": sum(a["initial_reason"] == "target_disclosure" for a in rows),
            "clue_actions": sum(a["action"] == "CLUE" for a in rows),
            "vote_actions": sum(a["action"] == "VOTE" for a in rows),
            "target_disclosures": sum(a["reason"] == "target_disclosure" for a in rows),
            "total_actions": len(rows), "vote_ties": sum(r["tie"] for r in game.history),
            "rounds": game.history, "round_metrics": round_stats,
            "duration_seconds_this_session": duration,
            "api_latency_seconds": sum(a["latency_seconds"] for a in rows),
            **{k: sum_known(rows, k) for k in ("input_tokens", "output_tokens", "total_tokens", "actual_cost_usd", "estimated_cost_usd")},
            "missing_usage_actions": sum(a["total_tokens"] is None for a in rows),
            "unavailable_cost_actions": sum(bool(a.get("cost_unavailable_validation_attempts", 0)) or
                                            (a["actual_cost_usd"] is None and a["estimated_cost_usd"] is None) for a in rows),
            "error_metadata": [], "completed_at": now()}


async def play(service, store, scenario, condition, run_id, demos):
    start = time.monotonic()
    game_id = f"{run_id}/{scenario['scenario_id']}/{condition.id}"
    if game_id in store.games:
        return store.games[game_id]
    store.append("events.jsonl", {"event": "game_started_or_resumed", "game_id": game_id, "timestamp": now()})
    game, rows = Game(scenario), []

    async def act(player, action, view):
        model, technique = condition.assignment(view.role, action)
        aid = f"{game_id}/r{game.round}/{action}/{player}"
        messages = build_prompt(view, action, technique, demos)
        if aid in store.actions:
            record = store.actions[aid]
            if record["prompt_hash"] != digest(messages):
                raise ValueError("Reconstructed action differs from checkpoint")
        else:
            validations = []
            for number in range(2):  # One initial completion, at most one correction.
                vid = aid if number == 0 else f"{aid}/correction-1"
                attempt_prompt = messages if number == 0 else build_prompt(view, action, technique, demos, correction=True)
                if vid in store.validations:
                    validation = store.validations[vid]
                    if validation["prompt_hash"] != digest(attempt_prompt):
                        raise ValueError("Reconstructed validation differs from checkpoint")
                else:
                    result = await service.call(attempt_prompt, model, technique, vid, game_id)
                    parsed = parse_response(result["raw_response"], technique, action, player, list(view.active_players),
                                            scenario["word"], result["finish_reason"], role=view.role, hint=view.hint)
                    validation = {**result, **asdict(parsed), "validation_id": vid, "validation_attempt": number,
                                  "action_id": aid, "game_id": game_id, "condition": condition.id,
                                  "scenario_id": scenario["scenario_id"], "round": game.round,
                                  "player": player, "role": view.role, "model": model, "technique": technique,
                                  "action": action, "prompt": attempt_prompt, "prompt_hash": digest(attempt_prompt),
                                  "timestamp": now()}
                    # Persist the failed first response before spending on its correction.
                    store.append("validations.jsonl", validation)
                validations.append(validation)
                if validation["valid"] or validation.get("terminal_loss"):
                    break
            first, last = validations[0], validations[-1]
            totals = {k: (sum(v[k] for v in validations) if all(v.get(k) is not None for v in validations) else None)
                      for k in ("input_tokens", "output_tokens", "total_tokens")}
            totals.update({k: sum_known(validations, k) for k in ("actual_cost_usd", "estimated_cost_usd")})
            record = {"action_id": aid, "game_id": game_id, "condition": condition.id,
                      "scenario_id": scenario["scenario_id"], "round": game.round,
                      "player": player, "role": view.role, "model": model, "technique": technique,
                      **last, **totals, "action": action, "prompt": messages, "prompt_hash": digest(messages),
                      "final_prompt_hash": last["prompt_hash"],
                      "validation_ids": [v["validation_id"] for v in validations],
                      "validation_attempt_count": len(validations), "initial_valid": first["valid"],
                      "initial_reason": first["reason"], "correction_attempted": len(validations) == 2,
                      "correction_succeeded": len(validations) == 2 and last["valid"],
                      "latency_seconds": sum(v["latency_seconds"] for v in validations),
                      "retry_count": sum(v["retry_count"] for v in validations),
                      "cost_unavailable_validation_attempts": sum(v.get("actual_cost_usd") is None and
                                                                  v.get("estimated_cost_usd") is None for v in validations),
                      "timestamp": now()}
            store.append("actions.jsonl", record)
        rows.append(record)
        return Parsed(record["value"], record["valid"], record["reason"], record["rationale"],
                      record.get("parse_format"), record.get("format_recovered", False), record.get("terminal_loss", False), record.get("inferred_secret"))

    while not game.winner:
        for player in game.order:
            parsed = await act(player, "CLUE", game.view(player))
            game.add_clue(player, parsed)
            if game.winner:
                break
        if game.winner:
            break  # No remaining clues or votes after terminal disclosure.
        # Construct ALL immutable views before starting any vote; commit only after all return.
        players = tuple(game.active)
        views = {p: game.view(p) for p in players}
        results = await asyncio.gather(*(act(p, "VOTE", views[p]) for p in players), return_exceptions=True)
        errors = [r for r in results if isinstance(r, BaseException)]
        if errors:
            raise errors[0]
        game.resolve({p: r.value if r.valid else None for p, r in zip(players, results)})
    record = game_summary(game, rows, game_id, condition.id, time.monotonic() - start)
    game_events = [e for e in store.read("events.jsonl") if e.get("game_id") == game_id]
    record["error_metadata"] = [e for e in game_events if e["event"] == "game_paused"]
    record["duration_seconds_active_sessions"] = record["duration_seconds_this_session"] + sum(
        e.get("duration_seconds_this_session", 0) for e in record["error_metadata"])
    store.append("games.jsonl", record)
    return record


async def run_experiment(directory, run_id, config=None, split="evaluation", games=100,
                         conditions=None, live=False, resume=False, freeze=None, backend=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Run ID must be a simple directory name")
    store = Store(Path(directory) / run_id)
    client = None
    try:
        manifest, schedule, demos = prepare(store, run_id, config, split, games,
                                            conditions or [f"C{i}" for i in range(1, 13)], live, resume, freeze)
        cfg = manifest["config"]
        client = backend or (OpenRouter(cfg) if live else Mock())
        service = Service(cfg, client, store, live)
        ids = [c["id"] for c in manifest["conditions"]]
        jobs = iter(execution_order(schedule, ids, cfg["seed"]))
        failures = []
        started = time.monotonic()
        last_progress = 0.0
        recent_games = []

        def progress(force=False):
            nonlocal last_progress
            if not force and time.monotonic() - last_progress < 5:
                return
            last_progress = time.monotonic()
            counts = dict(Counter(g["condition"] for g in store.games.values()))
            invalid = sum(not a["valid"] for a in store.actions.values())
            initial_invalid = sum(not v["valid"] for v in store.validations.values() if v["validation_attempt"] == 0)
            corrections = sum(v["validation_attempt"] == 1 for v in store.validations.values())
            correction_successes = sum(v["validation_attempt"] == 1 and v["valid"] for v in store.validations.values())
            recovered = sum(a.get("format_recovered", False) for a in store.actions.values())
            reasons = dict(Counter(a["reason"] for a in store.actions.values() if not a["valid"]))
            starts = sum(a["event"] == "start" for a in store.attempts)
            unique = len({a["action_id"] for a in store.attempts if a["event"] == "start"})
            responses = [a["response"] for a in store.attempts if a.get("response")]
            latency = sum(r["latency_seconds"] for r in responses) / len(responses) if responses else 0
            now_mono = time.monotonic()
            service.recent_successes[:] = [t for t in service.recent_successes if t >= now_mono - 60]
            recent_games[:] = [t for t in recent_games if t >= now_mono - 60]
            rate = len(service.recent_successes) / 60
            games_rate = len(recent_games) / 60
            remaining = len(schedule) * len(ids) - len(store.games)
            eta = f"{remaining / games_rate / 60:.0f}m" if games_rate else "unknown"
            cooldown = service.pacer.remaining() if service.pacer else {}
            print(f"completed={len(store.games)}/{len(schedule)*len(ids)} conditions={counts} "
                  f"requests={starts} transport_retries={starts-unique} initial_invalid={initial_invalid} "
                  f"corrections={corrections} corrected={correction_successes} invalid={invalid}/{len(store.actions)} "
                  f"recovered={recovered} invalid_reasons={reasons} mean_latency={latency:.2f}s "
                  f"guard_spend=${service.spent:.6f} elapsed={now_mono-started:.1f}s "
                  f"successful_rps_60s={rate:.2f} games_per_min_60s={len(recent_games)} eta={eta} "
                  f"in_flight={service.in_flight} waiting_permit={service.waiting_permit} "
                  f"waiting_cooldown={service.waiting_cooldown} waiting_retry={service.waiting_retry} "
                  f"cooldown_remaining={cooldown} last_transport_error={getattr(service, 'last_transport_error', None)}", flush=True)

        async def worker():
            while not service.halted.is_set():
                try:
                    cid, scenario = next(jobs)
                except StopIteration:
                    return
                gid = f"{run_id}/{scenario['scenario_id']}/{cid}"
                if gid in store.games:
                    continue
                game_start = time.monotonic()
                try:
                    await play(service, store, scenario, CONDITIONS[cid], run_id, demos)
                    recent_games.append(time.monotonic())
                except Exception as exc:
                    service.halted.set()
                    failures.append({"game_id": gid, "error_type": type(exc).__name__})
                    if isinstance(exc, (Paused, ValueError)):
                        failures[-1]["reason"] = str(exc)
                    store.append("events.jsonl", {"event": "game_paused", **failures[-1], "timestamp": now(),
                                                  "duration_seconds_this_session": time.monotonic() - game_start})
                progress()

        async def heartbeat():
            while True:
                await asyncio.sleep(30)
                progress()

        ticker = asyncio.create_task(heartbeat())
        try:
            await asyncio.gather(*(worker() for _ in range(cfg["game_workers"])))
        finally:
            ticker.cancel()
            await asyncio.gather(ticker, return_exceptions=True)
        planned = {f"{run_id}/{s['scenario_id']}/{c}" for s in schedule for c in ids}
        status = {"status": "complete" if len(store.games) == len(planned) else "paused",
                  "completed": len(store.games), "planned": len(planned),
                  "initial_invalid_actions": sum(not v["valid"] for v in store.validations.values() if v["validation_attempt"] == 0),
                  "correction_attempts": sum(v["validation_attempt"] == 1 for v in store.validations.values()),
                  "correction_successes": sum(v["validation_attempt"] == 1 and v["valid"] for v in store.validations.values()),
                  "final_invalid_actions": sum(not a["valid"] for a in store.actions.values()),
                  "incomplete_game_ids": sorted(planned - store.games.keys()), "errors": failures,
                  **accounting(store.attempts), "updated_at": now()}
        atomic_json(store.path / "status.json", status)
        progress(force=True)
        return status
    finally:
        if client is not None:
            await client.close()
        store.close()
