import argparse
import asyncio
import json
import sys
from pathlib import Path

from .conditions import CONDITIONS
from .game import random_baseline
from .inference import validate_config
from .runner import run_experiment
from .storage import atomic_json
from .trials import load_banks, make_schedule, speaking_position_counts


def selected(value):
    result = value.upper().split(",")
    if len(set(result)) != len(result) or any(c not in CONDITIONS for c in result):
        raise argparse.ArgumentTypeError("Use unique IDs C1..C15, comma-separated")
    return result


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return value


def parser():
    p = argparse.ArgumentParser(description="Imposter experiments: all inference is mock unless --live is explicit")
    sub = p.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="Validate banks and print plan; no network")
    run = sub.add_parser("run", help="Run/resume matched games")
    smoke = sub.add_parser("smoke", help="Opt-in one-game C3 pilot exercising both model routes")
    for cmd in (plan, run, smoke):
        cmd.add_argument("--config", default=None)
        cmd.add_argument("--games", type=positive, default=None)
        cmd.add_argument("--split", choices=("pilot", "evaluation"), default=None)
        cmd.add_argument("--conditions", type=selected, default=None)
        for flag, kind in (("seed", int), ("concurrency", positive), ("game-workers", positive),
                           ("budget-usd", float), ("temperature", float), ("top-p", float),
                           ("max-tokens", positive), ("cot-max-tokens", positive)):
            cmd.add_argument("--"+flag, type=kind, default=None)
    for cmd in (run, smoke):
        mode = cmd.add_mutually_exclusive_group(required=True)
        mode.add_argument("--mock", action="store_true")
        mode.add_argument("--live", action="store_true")
        cmd.add_argument("--run-id", default=None)
        cmd.add_argument("--runs-dir", default="runs")
        cmd.add_argument("--resume", action="store_true")
        cmd.add_argument("--freeze", help="Author review receipt required for live evaluation")
    for name in ("analyze", "transcripts", "estimate"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--run-id", required=True)
        cmd.add_argument("--runs-dir", default="runs")
        if name == "analyze":
            cmd.add_argument("--bootstrap", type=positive, default=5000)
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--no-invalid-sensitivity", action="store_true")
        elif name == "transcripts":
            cmd.add_argument("--per-stratum", type=positive, default=1)
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--include-rationales", action="store_true")
        else:
            cmd.add_argument("--games", type=positive, default=100)
    sim = sub.add_parser("simulate", help="Zero-cost random-voting reference")
    sim.add_argument("--games", type=positive, default=50000)
    sim.add_argument("--seed", type=int, default=42)
    audit = sub.add_parser("audit-formats", help="Reparse saved responses offline; never change game results")
    audit.add_argument("--run-id", required=True)
    audit.add_argument("--runs-dir", default="runs")
    audit.add_argument("--output", required=True, help="Report directory outside the source run")
    providers = sub.add_parser("providers", help="Read-only network call to list current endpoints (no inference)")
    providers.add_argument("--output", default="configs/endpoints.json")
    providers.add_argument("--config", default="configs/experiment.json")
    pin = sub.add_parser("pin", help="Verify chosen endpoint tags against fresh API metadata and write config")
    pin.add_argument("--config", default="configs/experiment.json")
    pin.add_argument("--small", required=True, help="Exact 8B endpoint tag from providers")
    pin.add_argument("--large", required=True, help="Exact 70B endpoint tag from providers")
    pin.add_argument("--output", default="configs/pinned.json")
    freeze = sub.add_parser("freeze", help="Record completed author review; does not run inference")
    freeze.add_argument("--config", required=True)
    freeze.add_argument("--reviewed", action="store_true")
    freeze.add_argument("--games", type=positive, default=100)
    freeze.add_argument("--conditions", type=selected, default=None)
    freeze.add_argument("--output", default="configs/frozen.json")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 2 if isinstance(result, dict) and result.get("status") == "paused" else 0
    except KeyboardInterrupt:
        print("Interrupted. Durable checkpoints retained; use --resume.", file=sys.stderr)
        return 130
    except Exception as exc:
        # Do not print raw API exception bodies, request headers or environment secrets.
        message = str(exc) if isinstance(exc, (ValueError, FileNotFoundError)) else type(exc).__name__
        print(f"Stopped: {message}", file=sys.stderr)
        return 2


def dispatch(args):
    if args.command == "audit-formats":
        from .format_audit import audit_formats
        return audit_formats(Path(args.runs_dir) / args.run_id, args.output)
    if args.command == "simulate":
        return random_baseline(args.games, args.seed)
    if args.command in {"providers", "pin", "freeze"}:
        from .providers import discover, endpoint_summary, freeze, pin
        if args.command == "providers":
            data = asyncio.run(discover())
            atomic_json(args.output, data)
            cfg = json.loads(Path(args.config).read_text())
            cap = max(cfg["max_tokens"], cfg["cot_max_tokens"])
            return {"output": args.output, "retrieved_at": data["retrieved_at"],
                    "endpoints": {k: [endpoint_summary(e, cfg["routes"][k]["model"], cap)
                                      for e in v["endpoints"]] for k, v in data["models"].items()}}
        cfg = json.loads(Path(args.config).read_text())
        if args.command == "pin":
            data = asyncio.run(discover())
            cfg = pin(pin(cfg, data, "8B", args.small), data, "70B", args.large)
            validate_config(cfg, live=True)
            atomic_json(args.output, cfg)
            return {"output": args.output, "routes": cfg["routes"]}
        receipt = freeze(cfg, args.reviewed, args.games, args.conditions)
        atomic_json(args.output, receipt)
        return {"output": args.output, **receipt}
    if args.command in {"analyze", "transcripts", "estimate"}:
        from .analysis import analyze, estimate_from_pilot, export_transcripts
        path = Path(args.runs_dir) / args.run_id
        if args.command == "analyze":
            return analyze(path, args.bootstrap, args.seed, args.no_invalid_sensitivity)
        if args.command == "transcripts":
            return export_transcripts(path, args.per_stratum, args.seed, args.include_rationales)
        return estimate_from_pilot(path, args.games)
    overrides = {k: getattr(args, k) for k in ("seed", "concurrency", "game_workers", "budget_usd", "temperature", "top_p", "max_tokens", "cot_max_tokens") if getattr(args, k) is not None}
    if getattr(args, "resume", False):
        if args.command == "smoke" or overrides or args.config or args.games or args.split or args.conditions or args.freeze:
            raise ValueError("Resume uses frozen settings: supply only --run-id, mode, --resume and optionally --runs-dir")
        if not args.run_id:
            raise ValueError("--run-id is required")
        return asyncio.run(run_experiment(args.runs_dir, args.run_id, live=args.live, resume=True))
    cfg = json.loads(Path(args.config or "configs/experiment.json").read_text())
    cfg.update(overrides)
    validate_config(cfg, live=getattr(args, "live", False))
    split = args.split or ("pilot" if args.command == "smoke" else "evaluation")
    games = args.games or (1 if args.command == "smoke" else 5 if split == "pilot" else 100)
    conditions = args.conditions or (["C3"] if args.command == "smoke" else [f"C{i}" for i in range(1, 13)])
    if args.command == "smoke" and (split != "pilot" or games != 1 or conditions != ["C3"]):
        raise ValueError("Smoke is fixed to one pilot scenario in C3; use run for other settings")
    words, demos = load_banks(cfg["words"], cfg["demonstrations"])
    schedule = make_schedule(words, split, games, cfg["seed"], **(
        {"pilot_categories": cfg["pilot_categories"]} if "pilot_categories" in cfg else {}))
    if args.command == "plan":
        from collections import Counter
        return {"mode": "PLAN (no inference)", "split": split, "scenarios": len(schedule),
                "conditions": [CONDITIONS[c].to_dict() for c in conditions],
                "games_per_condition": games, "total_games": games*len(conditions),
                "maximum_logical_actions": games*len(conditions)*24,
                "maximum_validation_completions": games*len(conditions)*48,
                "minimum_logical_actions": games*len(conditions),
                "imposter_ids": dict(Counter(s["imposter_id"] for s in schedule)),
                "initial_positions": dict(Counter(s["initial_imposter_position"] for s in schedule)),
                "first_round_player_positions": speaking_position_counts(schedule),
                "category_counts": dict(sorted(Counter(s["category"] for s in schedule).items())),
                "budget_usd": cfg["budget_usd"],
                "providers_pinned": all(r.get("verified_at") for r in cfg["routes"].values())}
    if not args.run_id:
        raise ValueError("--run-id is required; use separate names for mock, smoke, pilot and evaluation")
    return asyncio.run(run_experiment(args.runs_dir, args.run_id, cfg, split, games, conditions,
                                      args.live, freeze=args.freeze))


if __name__ == "__main__":
    raise SystemExit(main())
