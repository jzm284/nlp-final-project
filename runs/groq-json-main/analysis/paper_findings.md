# Paper results brief: `groq-json-main`

**Run status:** LIVE / evaluation / complete; 1,200/1,200 games across 12 conditions (100 each).
**Analysis:** 20,000 bootstrap draws, seed 42; all estimates are descriptive with 95% intervals where shown. No p-values or multiplicity-adjusted claims are reported.

## Findings to consider highlighting

1. **The model assigned to the impostor was associated with the largest matched difference.** With 70B ordinary players held fixed, the 70B-impostor condition (C2) won 90/100 trials (90.0%) versus 55/100 (55.0%) for the 8B impostor (C3): +35.0 pp paired difference (95% bootstrap CI +24.0 pp to +46.0 pp; 100 matched scenarios). Secret-word guesses accounted for 88 and 39 wins, respectively. Vote accuracy was 15.3% vs 28.9%; paired difference -13.6 pp (95% CI -20.1 pp to -7.4 pp).

2. **Few-shot clue prompting is a promising 8B-impostor result, while CoT effects are less clear.** C5 (few-shot clues) had an imposter win rate of 43.0% versus 56.0% in the zero-shot control, a paired change of -13.0 pp (95% CI -24.0 pp to -2.0 pp). Vote accuracy changed by +5.0 pp (95% CI +0.4 pp to +9.6 pp). The intervals are nominal and the study reports many prespecified contrasts, so present this as suggestive unless supported by a multiplicity plan or replication.

3. **Changing the ordinary-team model was associated with a large difference against a 70B impostor.** Comparing C2 (70B ordinary players) with C4 (8B ordinary players), the paired imposter-win difference was +25.0 pp (95% CI +15.0 pp to +36.0 pp); vote-accuracy difference was -15.2 pp (95% CI -22.8 pp to -7.6 pp). The ordinary-model change affects both ordinary players' clues and votes, so this is not an isolated detector-size effect. Interpret vote accuracy alongside the fact that guess-ending trials have fewer or no votes.

4. **Word guesses were a major terminal pathway:** 635/1,200 trials (52.9%) ended in an exact secret-word guess; 328/1,200 (27.3%) had no vote opportunities. Across the remaining recorded votes, 1,529/5,433 were correct (28.1%). This makes the guess rule central to the interpretation and makes a no-guess 40% random-elimination reference unsuitable as a direct baseline.

## Protocol and data-quality checks

- All 100 shared scenario IDs appear in each of the 12 conditions; no planned games are missing. Initial impostor positions are balanced at 20 appearances in each speaking position.
- Across 16,080 logical actions, 34 first responses were invalid (0.21%); 34 received the allowed correction, 26 were corrected successfully, and 8 actions remained invalid (0.05%). The 8 target-disclosure flags are rejected outputs recorded as invalid; they were not accepted as game clues or votes.
- Recorded request accounting: 16,230 attempts, $3.1123 actual cost, $3.3420 guard spend including $0.2297 reserved for 116 attempts without returned cost metadata.

## Limits and interpretation

- These are results for the two pinned model variants, provider route, prompt formats, word bank, and game protocol in this run. Model size is not isolated as a general causal factor.
- Trial outcomes are matched by scenario; vote opportunities are not equal because a correct guess ends the trial. Vote accuracy is conditional on votes that occurred, and later-round accuracy is additionally conditional on surviving earlier rounds.
- The run reports many contrasts. Confidence intervals are unadjusted; avoid claims based on isolated borderline intervals without a preregistered multiplicity strategy or replication.
- The 8B few-shot finding and any prompting comparisons should be framed as condition-specific. CoT changed the output allowance along with the prompting instructions, so it is not a pure reasoning-style intervention.
- Do not pool pilot, earlier, or older-protocol runs with this evaluation.

## Files

- `conditions.csv`, `contrasts.csv`, `action_diagnostics.csv`, `round_diagnostics.csv`, `position_diagnostics.csv`
- `paper_summary.csv`: compact per-condition table with model/technique assignments and outcome rates
- `games.csv`, `actions.csv`, `missingness.csv`, `report.json`: parseable game/action exports and analysis metadata
- `win_rate.png` / `.pdf`, `vote_accuracy.png` / `.pdf`, `prompting_effects.png` / `.pdf`, `win_reasons.png` / `.pdf`
