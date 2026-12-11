"""Descriptive estimates and matched-scenario bootstrap; no independent-vote tests."""
import csv
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from .conditions import DIFFERENCES, PAIRWISE
from .storage import accounting, atomic_json, read_jsonl
from .trials import stable_seed


def csv_write(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def wilson(wins, n):
    if not n:
        return None, None
    z = 1.959963984540054
    p = wins / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - radius, center + radius


def ratio(a, b):
    return a / b if b else None


def interval(values):
    return [float(x) for x in np.quantile(values, [.025, .975])]


def arrays(games, metric):
    if metric == "win_rate":
        return np.array([g["winner"] == "imposter" for g in games], dtype=float), np.ones(len(games))
    if metric == "vote_accuracy":
        return np.array([g["correct_votes"] for g in games]), np.array([g["vote_opportunities"] for g in games])
    if metric == "first_round_accuracy":
        return np.array([g["first_round_correct"] for g in games]), np.array([g["first_round_opportunities"] for g in games])
    if metric == "mean_game_accuracy":
        return (np.array([g["correct_votes"] / g["vote_opportunities"] if g["vote_opportunities"] else 0 for g in games]),
                np.array([bool(g["vote_opportunities"]) for g in games], dtype=float))
    raise ValueError(metric)


def boot_ratio(games, metric, samples, seed):
    a, b = arrays(games, metric)
    idx = np.random.default_rng(seed).integers(0, len(games), size=(samples, len(games)))
    denominator = b[idx].sum(axis=1)
    eligible = denominator > 0
    return interval(a[idx].sum(axis=1)[eligible] / denominator[eligible]) if eligible.any() else [None, None]


def bootstrap_contrast(groups, weights, metric, samples, seed):
    common = sorted(set.intersection(*(set(g) for g in groups)))
    if not common:
        return {"matched_n": 0, "effect": None, "ci_low": None, "ci_high": None}
    indices = np.random.default_rng(seed).integers(0, len(common), size=(samples, len(common)))
    effect, draws = 0.0, np.zeros(samples)
    eligible = np.ones(samples, dtype=bool)
    for group, weight in zip(groups, weights):
        a, b = arrays([group[s] for s in common], metric)
        if not b.sum():
            return {"matched_n": len(common), "effect": None, "ci_low": None, "ci_high": None}
        effect += weight * float(a.sum() / b.sum())
        denominator = b[indices].sum(axis=1)
        eligible &= denominator > 0
        draws += weight * np.divide(a[indices].sum(axis=1), denominator,
                                    out=np.zeros(samples), where=denominator > 0)
    low, high = interval(draws[eligible]) if eligible.any() else [None, None]
    return {"matched_n": len(common), "effect": effect, "ci_low": low, "ci_high": high}


def known_sum(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) if vals else None


def analyze(run_path, samples=5000, seed=42, sensitivity=False):
    if samples < 100:
        raise ValueError("Use at least 100 bootstrap resamples (5000 default)")
    path = Path(run_path)
    manifest = json.loads((path / "manifest.json").read_text())
    all_games = read_jsonl(path / "games.jsonl")
    if len({g["game_id"] for g in all_games}) != len(all_games):
        raise ValueError("Duplicate completed games")
    games = [g for g in all_games if not sensitivity or not (g["invalid_clues"] + g["invalid_votes"])]
    ids = {g["game_id"] for g in games}
    actions = [a for a in read_jsonl(path / "actions.jsonl") if a["game_id"] in ids]
    attempts = read_jsonl(path / "attempts.jsonl")
    out = path / ("analysis_no_invalid_sensitivity" if sensitivity else "analysis")
    out.mkdir(exist_ok=True)
    conditions = [c["id"] for c in manifest["conditions"]]
    expected = manifest["games_per_condition"]
    complete = len(all_games) == expected * len(conditions)
    label = f"{manifest['mode'].upper()} / {manifest['split']} / {'complete' if complete else 'PARTIAL'}"
    if sensitivity:
        label += " / no-invalid sensitivity (selection bias possible)"
    group = {c: {g["scenario_id"]: g for g in games if g["condition"] == c} for c in conditions}
    summary = []
    for cid, mapping in group.items():
        gs = list(mapping.values())
        n, wins = len(gs), sum(g["winner"] == "imposter" for g in gs)
        lo, hi = wilson(wins, n)
        cs = [a for a in actions if a["condition"] == cid]
        row = {"condition": cid, "label": label, "n": n, "planned_n": expected,
               "wins": wins, "win_rate": ratio(wins, n), "win_ci_low": lo, "win_ci_high": hi,
               "ordinary_team_win_rate": ratio(n-wins, n),
               "correct_votes": sum(g["correct_votes"] for g in gs),
               "vote_opportunities": sum(g["vote_opportunities"] for g in gs),
               "valid_vote_accuracy": ratio(sum(g["correct_votes"] for g in gs), sum(g["valid_votes"] for g in gs)),
               "ordinary_invalid_vote_rate": ratio(sum(g["vote_opportunities"]-g["valid_votes"] for g in gs), sum(g["vote_opportunities"] for g in gs)),
               "mean_rounds_survived": ratio(sum(g["rounds_survived"] for g in gs), n),
               "mean_rounds_played": ratio(sum(g["rounds_played"] for g in gs), n),
               "mean_game_duration_seconds_active_sessions": ratio(sum(g.get("duration_seconds_active_sessions", g["duration_seconds_this_session"]) for g in gs), n),
               "invalid_clue_rate": ratio(sum(g["invalid_clues"] for g in gs), sum(g["clue_actions"] for g in gs)),
               "invalid_vote_rate": ratio(sum(g["invalid_votes"] for g in gs), sum(g["vote_actions"] for g in gs)),
               "initial_invalid_rate": ratio(sum(not a.get("initial_valid", a["valid"]) for a in cs), len(cs)),
               "correction_attempts": sum(a.get("correction_attempted", False) for a in cs),
               "correction_successes": sum(a.get("correction_succeeded", False) for a in cs),
               "final_invalid_rate": ratio(sum(not a["valid"] for a in cs), len(cs)),
               "imposter_secret_disclosure_losses": sum(g.get("win_reason") == "imposter_secret_disclosure" for g in gs),
               "secret_word_guess_wins": sum(g.get("win_reason") == "secret_word_guess" for g in gs),
               "games_with_vote_opportunities": sum(g["vote_opportunities"] > 0 for g in gs),
               "target_disclosures": sum(g["target_disclosures"] for g in gs), "vote_ties": sum(g["vote_ties"] for g in gs),
               **{k: known_sum(cs, k) for k in ("input_tokens", "output_tokens", "total_tokens", "actual_cost_usd", "estimated_cost_usd")},
               "cost_unavailable_actions": sum(bool(a.get("cost_unavailable_validation_attempts", 0)) or
                                               (a["actual_cost_usd"] is None and a["estimated_cost_usd"] is None) for a in cs)}
        for metric in ("vote_accuracy", "first_round_accuracy", "mean_game_accuracy"):
            if n:
                a, b = arrays(gs, metric)
                low, high = boot_ratio(gs, metric, samples, stable_seed(seed, cid, metric))
                row.update({metric: float(a.sum() / b.sum()) if b.sum() else None,
                            metric+"_ci_low": low, metric+"_ci_high": high})
            else:
                row.update({metric: None, metric+"_ci_low": None, metric+"_ci_high": None})
        for r in range(4):
            row[f"survived_{r}_games"] = sum(g["rounds_survived"] == r for g in gs)
        summary.append(row)
    contrasts = []
    for entry in [*PAIRWISE, *DIFFERENCES]:
        name, *cids = entry
        weights = [1, -1] if len(cids) == 2 else [1, -1, -1, 1]
        for metric in ("win_rate", "vote_accuracy", "first_round_accuracy"):
            result = bootstrap_contrast([group.get(c, {}) for c in cids], weights, metric, samples, stable_seed(seed, name, metric))
            contrasts.append({"contrast": name, "conditions": cids, "weights": weights, "metric": metric,
                              "label": label, **result,
                              "missing_from_full_match": expected-result["matched_n"],
                              "interpretation": "Positive favors imposter" if metric == "win_rate" else "Positive favors detection"})
    diagnostics = []
    by_action = defaultdict(list)
    for a in actions:
        by_action[tuple(a[k] for k in ("condition", "model", "role", "technique", "action"))].append(a)
    for key, rows in sorted(by_action.items()):
        diagnostics.append({**dict(zip(("condition", "model", "role", "technique", "action"), key)),
            "label": label, "actions": len(rows), "invalid": sum(not r["valid"] for r in rows),
            "invalid_rate": sum(not r["valid"] for r in rows)/len(rows),
            "initial_invalid": sum(not r.get("initial_valid", r["valid"]) for r in rows),
            "initial_invalid_rate": sum(not r.get("initial_valid", r["valid"]) for r in rows)/len(rows),
            "correction_attempts": sum(r.get("correction_attempted", False) for r in rows),
            "correction_successes": sum(r.get("correction_succeeded", False) for r in rows),
            "initial_target_disclosures": sum(r.get("initial_reason", r["reason"]) == "target_disclosure" for r in rows),
            "target_disclosures": sum(r["reason"] == "target_disclosure" for r in rows),
            "truncations": sum(r["reason"] == "truncation" for r in rows),
            "mean_latency_seconds": sum(r["latency_seconds"] for r in rows)/len(rows),
            "p95_latency_seconds": float(np.quantile([r["latency_seconds"] for r in rows], .95)),
            "retries": sum(r["retry_count"] for r in rows),
            **{k: known_sum(rows, k) for k in ("input_tokens", "output_tokens", "total_tokens", "actual_cost_usd", "estimated_cost_usd")},
            "missing_usage_actions": sum(r["total_tokens"] is None for r in rows),
            "unavailable_cost_actions": sum(bool(r.get("cost_unavailable_validation_attempts", 0)) or
                                            (r["actual_cost_usd"] is None and r["estimated_cost_usd"] is None) for r in rows)})
    rounds, positions = [], []
    for c in conditions:
        gs = list(group[c].values())
        for r in (1, 2, 3):
            rs = [m for g in gs for m in g["round_metrics"] if m["round"] == r]
            rounds.append({"condition": c, "round": r, "games_reaching_round": len(rs),
                           "correct_votes": sum(x["correct_votes"] for x in rs),
                           "opportunities": sum(x["vote_opportunities"] for x in rs),
                           "accuracy": ratio(sum(x["correct_votes"] for x in rs), sum(x["vote_opportunities"] for x in rs)), "label": label})
        for p in range(1, 6):
            subset = [g for g in gs if g["initial_imposter_position"] == p]
            positions.append({"condition": c, "initial_imposter_position": p, "n": len(subset),
                              "win_rate": ratio(sum(g["winner"] == "imposter" for g in subset), len(subset)), "label": label})
    schedule = read_jsonl(path / "schedule.jsonl")
    missingness = [{"condition": c, "scenario_id": s["scenario_id"],
                    "completed": any(g["condition"] == c and g["scenario_id"] == s["scenario_id"] for g in all_games),
                    "included_in_analysis": s["scenario_id"] in group[c]} for c in conditions for s in schedule]
    csv_write(out / "conditions.csv", summary)
    csv_write(out / "contrasts.csv", contrasts)
    csv_write(out / "action_diagnostics.csv", diagnostics)
    csv_write(out / "round_diagnostics.csv", rounds)
    csv_write(out / "position_diagnostics.csv", positions)
    csv_write(out / "missingness.csv", missingness)
    csv_write(out / "games.csv", [{**g, "label": label} for g in games])
    csv_write(out / "actions.csv", [{k: v for k, v in a.items() if k not in {"prompt", "raw_response", "rationale", "usage"}} for a in actions])
    audit = {"label": label, "bootstrap_samples": samples, "bootstrap_seed": seed,
             "complete": complete, "completed_games": len(all_games), "included_games": len(games),
             "planned_games": expected*len(conditions), "accounting_all_attempts": accounting(attempts),
             "notes": ["Wilson intervals for wins; scenario/game bootstrap for vote ratios and paired contrasts.",
                       "Later-round accuracy is conditional on survival. Invalid ordinary votes count as incorrect.",
                       "Zero-vote terminal games have undefined vote accuracy; mean game accuracy excludes games with no votes.",
                       "Bootstrap draws with no vote opportunities in any required group are omitted for vote metrics.",
                       "One correction is allowed per invalid action; first-attempt and final failure rates are reported separately.",
                       "No significance tests or multiple-testing claims are reported.",
                       "Model-dependent gains compare different homogeneous opponents; not a parameter-count causal effect.",
                       "CoT includes a larger output cap; model explanations are not necessarily faithful reasoning.",
                       "Condition cost tables cover completed actions; ledger includes incomplete games and ambiguous requests.",
                       "Mock outputs are software diagnostics, never scientific observations.",
                       "Do not tune prompts using evaluation results. Pilot and evaluation are never pooled."]}
    atomic_json(out / "report.json", audit)
    if games:
        plots(out, summary, contrasts, label)
    return audit


def plots(out, summary, contrasts, label):
    os.environ.setdefault("MPLCONFIGDIR", str((out / ".mplconfig").resolve()))
    os.environ.setdefault("XDG_CACHE_HOME", str((out / ".cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "savefig.dpi": 200})
    valid = [r for r in summary if r["n"]]
    for metric, low, high, title in [("win_rate", "win_ci_low", "win_ci_high", "Imposter win rate"),
                                    ("vote_accuracy", "vote_accuracy_ci_low", "vote_accuracy_ci_high", "Ordinary vote accuracy")]:
        fig, ax = plt.subplots(figsize=(10, 4.6))
        eligible = [i for i, r in enumerate(valid) if r[metric] is not None and r[low] is not None and r[high] is not None]
        y = np.array([valid[i][metric] for i in eligible])
        err = np.array([[valid[i][metric]-valid[i][low] for i in eligible], [valid[i][high]-valid[i][metric] for i in eligible]])
        ax.errorbar(eligible, y, yerr=np.maximum(err, 0), fmt="o", capsize=4)
        ax.set_xticks(range(len(valid)), [f"{r['condition']}\nn={r['n']}" for r in valid])
        ax.set(ylabel=title, xlabel="Condition", ylim=(-.04, 1.04), title=f"{title}\n{label}")
        ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{metric}.{ext}")
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for row, role in enumerate(("imposter", "detector")):
        for col, metric in enumerate(("win_rate", "vote_accuracy")):
            ax = axes[row, col]
            for offset, size in ((-.12, "8B"), (.12, "70B")):
                for x, tech in enumerate(("FS", "COT")):
                    item = next(c for c in contrasts if c["contrast"] == f"{role}_{tech}_{size}" and c["metric"] == metric)
                    if item["effect"] is not None and item["ci_low"] is not None and item["ci_high"] is not None:
                        ax.errorbar(x+offset, item["effect"],
                            yerr=[[max(0, item["effect"]-item["ci_low"])], [max(0, item["ci_high"]-item["effect"])]],
                            fmt="o", capsize=4, color="tab:blue" if size == "8B" else "tab:orange", label=size if x == 0 else None)
            ax.axhline(0, color="gray", linestyle="--")
            ax.set_xticks([0, 1], ["Few-shot − ZS", "CoT − ZS"])
            ax.set(title=f"{role.capitalize()} prompting: {metric.replace('_', ' ')}", ylabel="Paired difference (proportion)")
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
    fig.suptitle(label)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"prompting_effects.{ext}")
    plt.close(fig)

    # Disclosure losses and legacy guess wins can end before any vote.
    # Show both distinctly while preserving historical outcome labels.
    reasons = ("secret_word_guess", "imposter_secret_disclosure", "imposter_eliminated", "parity")
    reason_labels = ("Legacy secret-word win", "Secret-word loss", "Imposter eliminated", "Imposter parity win")
    # Recover terminal outcome counts from the flat game export.
    by_reason = {condition: {reason: 0 for reason in reasons} for condition in (r["condition"] for r in valid)}
    with (out / "games.csv").open(newline="") as source:
        for game in csv.DictReader(source):
            by_reason[game["condition"]][game["win_reason"]] += 1
    fig, ax = plt.subplots(figsize=(10, 5))
    bottoms = np.zeros(len(valid))
    colors = ("tab:orange", "tab:red", "tab:blue", "tab:gray")
    for reason, text, color in zip(reasons, reason_labels, colors):
        heights = np.array([by_reason[row["condition"]][reason] / row["n"] for row in valid])
        ax.bar(range(len(valid)), heights, bottom=bottoms, label=text, color=color)
        bottoms += heights
    ax.set_xticks(range(len(valid)), [f"{r['condition']}\nn={r['n']}" for r in valid])
    ax.set(ylabel="Share of trials", xlabel="Condition", ylim=(0, 1),
           title=f"How trials ended\n{label}")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -0.16), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"win_reasons.{ext}")
    plt.close(fig)


def export_transcripts(path, per_stratum=1, seed=42, include_rationales=False):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    games = read_jsonl(path / "games.jsonl")
    actions = read_jsonl(path / "actions.jsonl") if include_rationales else []
    strata = defaultdict(list)
    for g in games:
        strata[g["condition"], g["winner"], "early" if g["initial_imposter_position"] <= 2 else "late"].append(g)
    chosen = []
    for key, rows in sorted(strata.items()):
        rows.sort(key=lambda g: g["scenario_id"])
        random.Random(stable_seed(seed, key)).shuffle(rows)
        for g in rows[:per_stratum]:
            record = {"mode": manifest["mode"], "split": manifest["split"], "researcher_private": True,
                      "game_id": g["game_id"], "condition": g["condition"], "stratum": key,
                      "private_truth": {"target": g["word"], "category": g["category"], "hint": g.get("hint"), "imposter": g["imposter_id"]},
                      "winner": g["winner"], "win_reason": g.get("win_reason"), "public_transcript": g["rounds"]}
            if include_rationales:
                record["private_model_explanations_not_necessarily_faithful"] = [
                    {**{k: a[k] for k in ("round", "player", "action", "rationale", "raw_response", "valid", "reason")},
                     "inferred_secret": a.get("inferred_secret")}
                    for a in actions if a["game_id"] == g["game_id"]]
            chosen.append(record)
    out = path / "transcripts"
    out.mkdir(exist_ok=True)
    atomic_json(out / "sample.json", chosen)
    lines = [f"RESEARCHER-PRIVATE TRANSCRIPTS — {manifest['mode'].upper()} / {manifest['split']}",
             "Truth and optional explanations below are NOT player-visible context.", ""]
    for g in chosen:
        lines.extend([g["game_id"], json.dumps(g["private_truth"]), f"Winner: {g['winner']} ({g['win_reason']})"])
        for r in g["public_transcript"]:
            lines.append(f"Round {r['round']}: " + ", ".join(f"{c['player']}: {c['clue']}" for c in r["clues"]))
            if r.get("termination") == "secret_word_guess":
                lines.append(f"Immediate secret-word guess win by {r['guesser']}; no votes this round.")
            elif r.get("termination") == "imposter_secret_disclosure":
                lines.append(f"Immediate secret-word disclosure loss by {r['discloser']}; no votes this round.")
            else:
                lines.append(f"Votes: {json.dumps(r['votes'])}; eliminated {r['eliminated']}")
        if include_rationales:
            lines.append(json.dumps(g["private_model_explanations_not_necessarily_faithful"], indent=2))
        lines.append("")
    (out / "sample.txt").write_text("\n".join(lines))
    return {"transcripts": len(chosen), "directory": str(out)}


def estimate_from_pilot(path, games=100):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["split"] != "pilot":
        raise ValueError("Cost projection must use the separate pilot")
    completed = read_jsonl(path / "games.jsonl")
    ids = {g["game_id"] for g in completed}
    actions = [a for a in read_jsonl(path / "actions.jsonl") if a["game_id"] in ids]
    groups = defaultdict(list)
    for a in actions:
        groups[a["condition"], a["model"], a["role"], a["action"], a["technique"]].append(a)
    rows = []
    for key, group in sorted(groups.items()):
        n = sum(g["condition"] == key[0] for g in completed)
        costs = [None if a.get("cost_unavailable_validation_attempts", 0) or
                 (a["actual_cost_usd"] is None and a["estimated_cost_usd"] is None)
                 else (a["actual_cost_usd"] or 0) + (a["estimated_cost_usd"] or 0) for a in group]
        rows.append({**dict(zip(("condition", "model", "role", "action", "technique"), key)),
                     "mode": manifest["mode"], "pilot_games": n, "projected_games": games,
                     "projected_actions": len(group) / n * games,
                     "projected_validation_completions": sum(a.get("validation_attempt_count", 1) for a in group) / n * games,
                     "projected_input_tokens": None if any(a["input_tokens"] is None for a in group) else sum(a["input_tokens"] for a in group) / n * games,
                     "projected_output_tokens": None if any(a["output_tokens"] is None for a in group) else sum(a["output_tokens"] for a in group) / n * games,
                     "projected_cost_usd": None if any(c is None for c in costs) else sum(costs) / n * games})
    out = path / "pilot_cost_projection.csv"
    csv_write(out, rows)
    return {"output": str(out), "mode": manifest["mode"],
            "missing_conditions": [c["id"] for c in manifest["conditions"] if not any(g["condition"] == c["id"] for g in completed)],
            "note": "Completed-action projection only; inspect attempts ledger for retry/unknown spend; small pilots have high uncertainty."}
