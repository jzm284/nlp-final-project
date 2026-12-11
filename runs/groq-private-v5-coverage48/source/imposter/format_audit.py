"""Offline parsing diagnostics; never replay or rescore a game's trajectory."""
import csv
import json
from collections import Counter
from pathlib import Path

from .game import PARSER_VERSION, parse_response
from .storage import accounting, atomic_json, read_jsonl


def audit_formats(run_path, output):
    run_path, output = Path(run_path), Path(output)
    if output.resolve().is_relative_to(run_path.resolve()):
        raise ValueError("Write audits outside the source run directory")
    manifest = json.loads((run_path / "manifest.json").read_text())
    scenarios = {s["scenario_id"]: s for s in read_jsonl(run_path / "schedule.jsonl")}
    if not (run_path / "actions.jsonl").is_file():
        raise FileNotFoundError(run_path / "actions.jsonl")
    rows, groups = [], Counter()
    actions = read_jsonl(run_path / "actions.jsonl")
    validations = read_jsonl(run_path / "validations.jsonl")
    for action in actions:
        context = json.loads(action["prompt"][1]["content"])
        parsed = parse_response(action["raw_response"], action["technique"], action["action"],
                                action["player"], context["active_players"],
                                scenarios[action["scenario_id"]]["word"], action["finish_reason"], role=action["role"], hint=context.get("hint"))
        row = {k: action[k] for k in ("action_id", "condition", "model", "technique", "role", "action")}
        row.update(original_valid=action["valid"], original_reason=action["reason"],
                   original_value=action["value"], current_valid=parsed.valid,
                   current_reason=parsed.reason, current_value=parsed.value,
                   current_terminal_loss=parsed.terminal_loss,
                   parse_format=parsed.parse_format, format_recovered=parsed.format_recovered)
        rows.append(row)
        groups[tuple(row[k] for k in ("condition", "model", "technique", "role", "action")) +
               (action["reason"] or "valid", parsed.reason or "valid")] += 1
    summary = {
        "label": "OFFLINE FORMAT AUDIT — original snapshots only; not corrected game outcomes or a live forecast",
        "source_run": str(run_path), "source_protocol_hash": manifest["protocol_hash"],
        "parser_version": PARSER_VERSION, "actions": len(rows),
        "original_invalid": sum(not r["original_valid"] for r in rows),
        "current_invalid": sum(not r["current_valid"] for r in rows),
        "recovered_invalid": sum(not r["original_valid"] and r["current_valid"] for r in rows),
        "current_terminal_loss_actions": sum(r["current_terminal_loss"] for r in rows),
        "previously_valid_changed": sum(r["original_valid"] and
                                       (not r["current_valid"] or r["original_value"] != r["current_value"])
                                       for r in rows),
        "current_invalid_reasons": dict(Counter(r["current_reason"] for r in rows if not r["current_valid"])),
        "recorded_initial_invalid": sum(not a.get("initial_valid", a["valid"]) for a in actions),
        "recorded_correction_attempts": sum(a.get("correction_attempted", False) for a in actions),
        "recorded_correction_successes": sum(a.get("correction_succeeded", False) for a in actions),
        "validation_invalid_reasons": dict(Counter(v["reason"] for v in validations if not v["valid"])),
        "ledger": accounting(read_jsonl(run_path / "attempts.jsonl")),
        "output": str(output),
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "actions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["action_id"])
        writer.writeheader()
        writer.writerows(rows)
    with (output / "reasons.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "model", "technique", "role", "action", "original_reason", "current_reason", "count"])
        writer.writerows([*key, count] for key, count in sorted(groups.items()))
    with (output / "validation_reasons.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        keys = ["condition", "model", "technique", "role", "action", "validation_attempt"]
        writer.writerow([*keys, "reason", "count"])
        counts = Counter(tuple(v[k] for k in keys) + (v["reason"] or "valid",) for v in validations)
        writer.writerows([*key, count] for key, count in sorted(counts.items()))
    atomic_json(output / "summary.json", summary)
    return summary
