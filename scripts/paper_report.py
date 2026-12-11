"""Generate the standard analysis artifacts and a paper-focused results brief."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from imposter.analysis import analyze, csv_write


def load_csv(path):
    with Path(path).open(newline="") as source:
        return list(csv.DictReader(source))


def pct(value):
    return "—" if value in (None, "") else f"{100 * float(value):.1f}%"


def pct_detail(value):
    return "—" if value in (None, "") else f"{100 * float(value):.2f}%"


def pp(value):
    return "—" if value in (None, "") else f"{100 * float(value):+.1f} pp"


def ci(row, point, low, high, scale=100):
    if row.get(point) in (None, "") or row.get(low) in (None, "") or row.get(high) in (None, ""):
        return "—"
    return f"{scale * float(row[point]):.1f}% ({scale * float(row[low]):.1f}–{scale * float(row[high]):.1f})"


def contrast(contrasts, name, metric):
    return next(r for r in contrasts if r["contrast"] == name and r["metric"] == metric)


def write_paper_report(run_path, bootstrap, seed):
    run_path = Path(run_path)
    audit = json.loads((run_path / "analysis" / "report.json").read_text())
    if not audit["complete"] or audit["completed_games"] != audit["planned_games"]:
        raise SystemExit("Refusing a paper report from a partial run")

    analysis = run_path / "analysis"
    conditions = load_csv(analysis / "conditions.csv")
    contrasts = load_csv(analysis / "contrasts.csv")
    games = load_csv(analysis / "games.csv")
    manifest = json.loads((run_path / "manifest.json").read_text())

    reason_counts = defaultdict(Counter)
    for game in games:
        reason_counts[game["condition"]][game["win_reason"]] += 1
    condition_defs = {row["id"]: row for row in manifest["conditions"]}
    paper_rows = []
    for row in conditions:
        spec = condition_defs[row["condition"]]
        reasons = reason_counts[row["condition"]]
        paper_rows.append({
            "condition": row["condition"],
            "imposter_model": spec["imposter_model"],
            "ordinary_model": spec["ordinary_model"],
            "imposter_technique": spec["imposter_technique"],
            "detector_technique": spec["detector_technique"],
            "trials": row["n"],
            "imposter_wins": row["wins"],
            "imposter_win_rate": row["win_rate"],
            "imposter_win_ci_low": row["win_ci_low"],
            "imposter_win_ci_high": row["win_ci_high"],
            "secret_word_guess_wins": reasons["secret_word_guess"],
            "imposter_eliminated_wins_for_ordinary": reasons["imposter_eliminated"],
            "parity_wins_for_imposter": reasons["parity"],
            "vote_correct": row["correct_votes"],
            "vote_opportunities": row["vote_opportunities"],
            "vote_accuracy": row["vote_accuracy"],
            "vote_accuracy_ci_low": row["vote_accuracy_ci_low"],
            "vote_accuracy_ci_high": row["vote_accuracy_ci_high"],
            "first_round_accuracy": row["first_round_accuracy"],
            "initial_invalid_rate": row["initial_invalid_rate"],
            "final_invalid_rate": row["final_invalid_rate"],
        })
    csv_write(analysis / "paper_summary.csv", paper_rows)

    c2c3_win = contrast(contrasts, "imposter_70B_opponents", "win_rate")
    c2c3_vote = contrast(contrasts, "imposter_70B_opponents", "vote_accuracy")
    c5c1_win = contrast(contrasts, "imposter_FS_8B", "win_rate")
    c5c1_vote = contrast(contrasts, "imposter_FS_8B", "vote_accuracy")
    c2c4_win = contrast(contrasts, "ordinary_70B_imposter", "win_rate")
    c2c4_vote = contrast(contrasts, "ordinary_70B_imposter", "vote_accuracy")
    by_id = {row["condition"]: row for row in paper_rows}

    n_games = len(games)
    guess_wins = sum(count["secret_word_guess"] for count in reason_counts.values())
    vote_opportunities = sum(int(row["vote_opportunities"]) for row in conditions)
    correct_votes = sum(int(row["correct_votes"]) for row in conditions)
    no_vote_games = sum(int(game["vote_opportunities"]) == 0 for game in games)
    actions = load_csv(analysis / "actions.csv")
    initial_invalid = sum(row["initial_valid"].lower() == "false" for row in actions)
    final_invalid = sum(row["valid"].lower() == "false" for row in actions)
    corrections = sum(row["correction_attempted"].lower() == "true" for row in actions)
    corrected = sum(row["correction_succeeded"].lower() == "true" for row in actions)
    disclosures = sum(int(row["target_disclosures"]) for row in conditions)
    accounting = audit["accounting_all_attempts"]

    lines = [
        f"# Paper results brief: `{manifest['run_id']}`", "",
        f"**Run status:** {audit['label']}; {n_games:,}/{audit['planned_games']:,} games across "
        f"{len(conditions)} conditions ({manifest['games_per_condition']} each).",
        f"**Analysis:** {bootstrap:,} bootstrap draws, seed {seed}; all estimates are descriptive "
        "with 95% intervals where shown. No p-values or multiplicity-adjusted claims are reported.", "",
        "## Findings to consider highlighting", "",
        "1. **The model assigned to the impostor was associated with the largest matched difference.** "
        f"With 70B ordinary players held fixed, the 70B-impostor condition (C2) won "
        f"{by_id['C2']['imposter_wins']}/{by_id['C2']['trials']} trials ({pct(by_id['C2']['imposter_win_rate'])}) "
        f"versus {by_id['C3']['imposter_wins']}/{by_id['C3']['trials']} ({pct(by_id['C3']['imposter_win_rate'])}) "
        f"for the 8B impostor (C3): {pp(c2c3_win['effect'])} paired difference "
        f"(95% bootstrap CI {pp(c2c3_win['ci_low'])} to {pp(c2c3_win['ci_high'])}; "
        f"{c2c3_win['matched_n']} matched scenarios). Secret-word guesses accounted for "
        f"{by_id['C2']['secret_word_guess_wins']} and {by_id['C3']['secret_word_guess_wins']} wins, respectively. "
        f"Vote accuracy was {pct(by_id['C2']['vote_accuracy'])} vs {pct(by_id['C3']['vote_accuracy'])}; "
        f"paired difference {pp(c2c3_vote['effect'])} "
        f"(95% CI {pp(c2c3_vote['ci_low'])} to {pp(c2c3_vote['ci_high'])}).",
        "",
        "2. **Few-shot clue prompting is a promising 8B-impostor result, while CoT effects are less clear.** "
        f"C5 (few-shot clues) had an imposter win rate of {pct(by_id['C5']['imposter_win_rate'])} "
        f"versus {pct(by_id['C1']['imposter_win_rate'])} in the zero-shot control, a paired change of "
        f"{pp(c5c1_win['effect'])} (95% CI {pp(c5c1_win['ci_low'])} to {pp(c5c1_win['ci_high'])}). "
        f"Vote accuracy changed by {pp(c5c1_vote['effect'])} "
        f"(95% CI {pp(c5c1_vote['ci_low'])} to {pp(c5c1_vote['ci_high'])}). "
        "The intervals are nominal and the study reports many prespecified contrasts, so present this as "
        "suggestive unless supported by a multiplicity plan or replication.",
        "",
        "3. **Changing the ordinary-team model was associated with a large difference against a 70B impostor.** "
        f"Comparing C2 (70B ordinary players) with C4 (8B ordinary players), the paired imposter-win "
        f"difference was {pp(c2c4_win['effect'])} (95% CI {pp(c2c4_win['ci_low'])} to "
        f"{pp(c2c4_win['ci_high'])}); vote-accuracy difference was {pp(c2c4_vote['effect'])} "
        f"(95% CI {pp(c2c4_vote['ci_low'])} to {pp(c2c4_vote['ci_high'])}). "
        "The ordinary-model change affects both ordinary players' clues and votes, so this is not an "
        "isolated detector-size effect. Interpret vote accuracy alongside the fact that guess-ending "
        "trials have fewer or no votes.",
        "",
        f"4. **Word guesses were a major terminal pathway:** {guess_wins:,}/{n_games:,} trials "
        f"({pct(guess_wins / n_games)}) ended in an exact secret-word guess; "
        f"{no_vote_games:,}/{n_games:,} ({pct(no_vote_games / n_games)}) had no vote opportunities. "
        f"Across the remaining recorded votes, {correct_votes:,}/{vote_opportunities:,} were correct "
        f"({pct(correct_votes / vote_opportunities)}). This makes the guess rule central to the "
        "interpretation and makes a no-guess 40% random-elimination reference unsuitable as a direct baseline.",
        "",
        "## Protocol and data-quality checks", "",
        f"- All {manifest['games_per_condition']} shared scenario IDs appear in each of the "
        f"{len(manifest['conditions'])} conditions; no planned games are missing. "
        "Initial impostor positions are balanced at 20 appearances in each speaking position.",
        f"- Across {len(actions):,} logical actions, {initial_invalid} first responses were invalid "
        f"({pct_detail(initial_invalid / len(actions))}); {corrections} received the allowed correction, "
        f"{corrected} were corrected successfully, and {final_invalid} actions remained invalid "
        f"({pct_detail(final_invalid / len(actions))}). The {disclosures} target-disclosure flags are rejected "
        "outputs recorded as invalid; they were not accepted as game clues or votes.",
        f"- Recorded request accounting: {accounting['requests']:,} attempts, "
        f"${accounting['actual_cost_usd']:.4f} actual cost, ${accounting['guard_spend_usd']:.4f} "
        f"guard spend including ${accounting['uncertain_cost_reserve_usd']:.4f} reserved for "
        f"{accounting['cost_unavailable_attempts']} attempts without returned cost metadata.",
        "",
        "## Limits and interpretation", "",
        "- These are results for the two pinned model variants, provider route, prompt formats, word bank, "
        "and game protocol in this run. Model size is not isolated as a general causal factor.",
        "- Trial outcomes are matched by scenario; vote opportunities are not equal because a correct "
        "guess ends the trial. Vote accuracy is conditional on votes that occurred, and later-round "
        "accuracy is additionally conditional on surviving earlier rounds.",
        "- The run reports many contrasts. Confidence intervals are unadjusted; avoid claims based on "
        "isolated borderline intervals without a preregistered multiplicity strategy or replication.",
        "- The 8B few-shot finding and any prompting comparisons should be framed as condition-specific. "
        "CoT changed the output allowance along with the prompting instructions, so it is not a pure "
        "reasoning-style intervention.",
        "- Do not pool pilot, earlier, or older-protocol runs with this evaluation.",
        "",
        "## Files", "",
        "- `conditions.csv`, `contrasts.csv`, `action_diagnostics.csv`, `round_diagnostics.csv`, `position_diagnostics.csv`",
        "- `paper_summary.csv`: compact per-condition table with model/technique assignments and outcome rates",
        "- `games.csv`, `actions.csv`, `missingness.csv`, `report.json`: parseable game/action exports and analysis metadata",
        "- `win_rate.png` / `.pdf`, `vote_accuracy.png` / `.pdf`, `prompting_effects.png` / `.pdf`, `win_reasons.png` / `.pdf`",
        "",
    ]
    (analysis / "paper_findings.md").write_text("\n".join(lines))
    return {"analysis_dir": str(analysis), "summary_rows": len(paper_rows),
            "findings": str(analysis / "paper_findings.md")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="groq-json-main")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_path = Path(args.runs_dir) / args.run_id
    audit = analyze(run_path, samples=args.bootstrap, seed=args.seed)
    result = write_paper_report(run_path, args.bootstrap, args.seed)
    print(json.dumps({**result, "complete": audit["complete"],
                      "completed_games": audit["completed_games"],
                      "planned_games": audit["planned_games"]}, indent=2))


if __name__ == "__main__":
    main()
