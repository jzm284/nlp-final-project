# Imposter Syndrome experiments

A Python 3.11+ implementation of `CODEX_SPEC.md`: five players, one imposter, sequential one-word clues, simultaneous votes, plurality elimination, and parity victory. The twelve prespecified conditions compare Llama 3.1 8B and Llama 3.3 70B using ZS, few-shot, and CoT prompts. No LLM moderator, framework, external agent memory, human participants, or automated judge.

The repository originally contained only `start.py` and the revised specification; no original proposal file was available. This implements the revised five-player/OpenRouter design instead of the proposal's six-player/TACC design. `start.py` is preserved as the original connection example. Only `OPENROUTER_API_KEY` is used. The Groq key is ignored.

## Install and verify without spending credits

Run commands from this repository root. A local `.venv` has also been created during implementation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m imposter.cli plan --games 100
pytest -q
python -m imposter.cli run --mock --games 2 --run-id mock-test
python -m imposter.cli analyze --run-id mock-test
python -m imposter.cli transcripts --run-id mock-test
python -m imposter.cli simulate --games 50000 --seed 42
```

`plan`, mock runs, simulation, tests, and analysis never contact OpenRouter. The full default plan has **100 matched scenarios × 12 conditions = 1,200 games**, with at most **28,800 logical actions** and **57,600 validation completions** (one initial response plus at most one correction per action), plus bounded transport retries. `--games N` always means N per selected condition. A two-game mock run produces 24 games. Mock data is explicitly labeled and is not scientific evidence. `requirements-lock.txt` records the versions used in verification; use `pip install -r requirements-lock.txt` followed by `pip install -e '.[dev]'` to reproduce that environment on a compatible Python/platform.

## Vocabulary and exact speaking-position balance (protocol v2)

`data/words.csv` contains **100 distinct evaluation targets across 20 broad categories** (five per category), plus **20 disjoint pilot targets** (one per category). Categories are Food, Animals, Plants, Clothing and accessories, Household objects, Tools, Transportation, Buildings, Technology, Outdoor equipment, Landforms, Materials, Containers, Art supplies, Musical instruments, Personal care items, Toys and games, Body parts, Office supplies, and Medical supplies. Targets are familiar single alphabetic words; the categories admit many other plausible words beyond the selected examples. For example, Food contains apple, carrot, bread, cheese and rice, rather than restricting a target to a narrow food subtype.

Only the current category is shown to an imposter, never the word bank, its five candidates, the reserved list, or the schedule. Ordinary players additionally receive their own secret word. Broad categories avoid uniquely identifying the target; they cannot prevent a lucky guess or eliminate model prior preferences. Semantic breadth and familiarity still require author review. The loader rejects duplicate words, demo overlap, targets named directly in category labels, and departures from the 20-category/five-target evaluation design. This expands the original specification's roughly ten categories at the user's request without increasing the 100-trial sample size or the twelve conditions.

`reserved_words` in `data/demonstrations.json` is an **exclusion list for secret-word selection**, not a list of prohibited clues. Demo targets and explicitly listed variants (rain/rainfall/rainy, violin/violins, desert/deserts, thunder/thunderstorm, flute/flutes) cannot enter pilot or evaluation banks. The loader also excludes every exact word occurring elsewhere in the demonstration file, including example clues. This prevents few-shot conditions from seeing their eventual test target in a worked example. It does not establish that a pretrained model has never seen a word before. The reserved list itself is not added to prompts.

For **100 matched scenarios per condition**, every player P1-P5 occupies each first-round speaking position **exactly 20 times**. Each player is imposter 20 times: four in each position; its remaining 16 appearances per position are as an ordinary player. All twelve conditions reuse the same schedule, so these margins hold separately in every condition, not only after pooling them. Roles remain private; ordinary players know only their own role, and the imposter knows only its own role.

Scheduling uses seeded, randomized Latin-square blocks: each five-scenario block balances player positions and imposter IDs/positions, and each 25-scenario block balances all imposter-ID/position combinations. This is exact positional counterbalancing, not independent random sampling of all 120 full speaking permutations. Planned permutations for rounds two and three are independently counterbalanced too, but **actual later-round positions cannot have the same 20-each guarantee**: games terminate and eliminated players are removed. They are never made to act to fill a quota. Partial runs not divisible by five may also have unequal counts.

Inspect the first-round 5×5 count matrix and category counts without inference:

```bash
python -m imposter.cli plan --games 100
```

Verification: **46 tests pass**, including exact player/position and role/position margins across six seeds, short-run prefix stability, all twelve conditions end to end, and reserved-word/category regression checks. The default 100-scenario plan is saved locally at `runs/balance-v2-plan.json`.

This vocabulary/scheduling revision changes hashes and uses `protocol-v2` in the default config. Use new run IDs and a new review/freeze receipt; do not overwrite or pool earlier runs. Previously pinned config files retain their chosen routes, but should have their descriptive `version` updated to `protocol-v2` before the new pilot/freeze.

## Additional vocabulary sources

The supplied [Imposter.app list](https://imposter.app/imposter-game-words/), [Timeleft list](https://timeleft.com/tools/imposter-game/words/), and [GameOnFamily list](https://play.gameonfamily.com/imposter/words/) have been reviewed as candidate sources. `data/word_candidates.csv` contains **60 additional single-word candidates across 13 of our existing categories**, with a source URL for every entry. `data/word_sources.json` records selection notes and usage rules. This is a manually selected shortlist, not a full copy of those sites. Proposed category mappings are ours and should be reviewed before use.

The shortlist was checked for duplicate words, alphabetic syntax, overlap with the active pilot/evaluation bank, and overlap with demonstration tokens. No candidate is scheduled automatically. To use one, replace a target in the same category in `data/words.csv`, preserve the 100-target/20-category design and pilot separation, run `python -m imposter.cli plan --games 100`, then review/freeze the revised configuration under a new run ID. The current bank and exact speaking-position schedule are unchanged by adding these reference files.

Timeleft includes paired-word play; our protocol continues to give the imposter only the category. Do not import the paired-word rule or supply either candidate lists or source hints to agents. Site difficulty labels are not measured LLM difficulty, and public availability does not establish whether models encountered a list during pretraining.

## Select and verify OpenRouter endpoints

Keep your existing `.env` containing `OPENROUTER_API_KEY=...`, or set that environment variable. `.env`, run data, and virtual environments are ignored by Git. Never copy `.env` into a run directory. Set a provider-side key limit yourself (the spec suggests $5); this software does not create accounts, buy credits, or change account limits.

The shipped `configs/experiment.json` deliberately has **unverified/null provider and price settings**. It cannot launch paid inference until routes are pinned. These commands use read-only endpoint metadata requests, not paid generation:

```bash
python -m imposter.cli providers --output configs/endpoints.json
# Inspect the returned tags, precision, prices, supported parameters and availability.
# Replace the placeholders with EXACT tags from that inventory:
python -m imposter.cli pin --small 'EXACT_8B_TAG' --large 'EXACT_70B_TAG' --output configs/pinned.json
```

`pin` fetches fresh metadata again, checks model identities, sampling support and output limits, and records exact endpoint tags, provider names, prices and precision. Prefer the same provider and precision for both models when available; if they differ, record that as a confound. Unknown precision remains `unknown`. No endpoint choice was guessed or verified by paid inference during implementation.

Routing uses one `only`/`order` entry, `allow_fallbacks: false`, `require_parameters: true`, a quantization filter when known, and maximum prices set to the verified rates. Returned model/provider metadata is checked when available; a different model/provider pauses collection. Missing provider metadata is recorded as unavailable, not evidence of a verified returned endpoint. Endpoint precision is controlled by the routing constraint and advertised inventory, not independently measured. If a pinned route becomes unavailable or exceeds the price cap, the run pauses rather than switching providers.

Implementation references: [OpenRouter provider routing](https://openrouter.ai/docs/guides/routing/provider-selection), [model endpoint inventory](https://openrouter.ai/docs/api/api-reference/endpoints/list-all-endpoints-for-a-model), [response and usage fields](https://openrouter.ai/docs/api/reference/overview), and [usage accounting](https://openrouter.ai/docs/cookbook/administration/usage-accounting). Provider metadata must be checked again when preparing your pilot.

## Smoke, pilot, review, and final collection

Every paid command requires `--live`. No paid inference was performed during implementation. The smoke command runs one C3 pilot game, exercising both model routes, with at most 24 logical requests:

```bash
python -m imposter.cli smoke --live --config configs/pinned.json --run-id smoke-01

# First one game per condition, then five per condition in a separate pilot run.
python -m imposter.cli run --live --config configs/pinned.json --split pilot --games 1 --run-id pilot-01 --concurrency 8 --budget-usd 1
python -m imposter.cli analyze --run-id pilot-01
python -m imposter.cli run --live --config configs/pinned.json --split pilot --games 5 --run-id pilot-05 --concurrency 8 --budget-usd 1
python -m imposter.cli analyze --run-id pilot-05
python -m imposter.cli estimate --run-id pilot-05 --games 100
python -m imposter.cli transcripts --run-id pilot-05 --include-rationales
```

Pilot targets are disjoint from the 100 evaluation words and demonstrations. Pilot runs are never pooled with evaluation. Review `data/words.csv`, `data/demonstrations.json`, `src/imposter/prompts.py`, mechanical invalid-action policy, public vote history, tie rule, provider/precision/prices, costs and sample size. Check latency, refusal/format/truncation rates, and returned route metadata. Do not optimize prompts using evaluation outcomes. Obtain course approval for external inference if your course requires it.

After pilot review, edit `configs/pinned.json` to your final settings (for example, concurrency 16, game_workers 8, budget_usd 5). Freeze those exact settings and the intended sample size/condition set:

```bash
python -m imposter.cli freeze --config configs/pinned.json --games 100 --reviewed --output configs/frozen.json
python -m imposter.cli run --live --config configs/pinned.json --freeze configs/frozen.json --split evaluation --games 100 --run-id main
python -m imposter.cli run --resume --live --run-id main
python -m imposter.cli analyze --run-id main
```

The freeze receipt records your review; it is not proof a pilot succeeded. Changing code, prompts, banks, configuration, sample size or condition subset invalidates it. Resume loads the original manifest, not your current configuration file, and refuses code/dependency/config/schedule changes. Use a new run/config version after material changes; never pool incompatible runs silently. A budget limit cannot be silently raised on resume. Inspect/reconcile usage before deciding on a new collection plan.

## Other command-line experiments

Only C1–C12 are available. C1/C2 are reused baselines; do not collect them again for each comparison. Subsets are useful for debugging or a deliberately reviewed smaller plan:

```bash
# Model-assignment experiment A, with five matched mock games per condition:
python -m imposter.cli run --mock --games 5 --conditions C1,C2,C3,C4 --seed 123 --run-id mock-models

# Prompting experiment B; the subset still collects each baseline only once:
python -m imposter.cli run --mock --games 5 --conditions C1,C2,C5,C6,C7,C8,C9,C10,C11,C12 --run-id mock-prompts

# Change sampling or throughput during development/pilot, each in a separate run:
python -m imposter.cli run --mock --games 2 --temperature 0.4 --top-p 0.9 --concurrency 4 --game-workers 4 --max-tokens 32 --cot-max-tokens 256 --run-id mock-params

python -m imposter.cli analyze --run-id main --bootstrap 5000 --seed 42
python -m imposter.cli analyze --run-id main --no-invalid-sensitivity
python -m imposter.cli transcripts --run-id main --per-stratum 1 --seed 42
```

Changing inference parameters defines a different configuration, not an extra condition in the prespecified matrix. Put final choices into the config before freezing. Custom `--runs-dir` is supported. Shell wrappers in `scripts/` provide equivalent mock, pilot, and final workflows; `run_pilot.sh` and `run_main.sh` perform paid inference when explicitly invoked. All commands exit nonzero when a run pauses or fails.

## Information boundaries and game rules

- `Game` owns private truth; immutable `PlayerView` contains only permitted information. Only ordinary players receive `secret_word`. Other roles, model/condition identities, rejected answers, validation reasons and private explanations never enter another player's context.
- Clues are sequential. Voting uses one frozen transcript for all living players, including corrections. No player sees same-round votes, and eliminated players make no requests.
- The imposter wins immediately if their accepted CLUE answer exactly matches the secret word (case-insensitive after formatting normalization). This ends the **trial**, including remaining clue turns and voting. A wrong guess is treated as a normal clue. There is no separate guessing phase or penalty for an otherwise legal wrong guess.
- Ordinary-player clues must not disclose the word. The moderator blocks the exact word, regular plurals, bank-specific irregular plurals, possessives, hyphenated components, and spelling the word with separators. For example, `tractor`, `tractors`, `tractor's`, `tractor-like` and `t-r-a-c-t-o-r` are blocked for an ordinary player. The publication boundary rechecks accepted clues. This is deterministic lexical validation, not a semantic judge; synonyms remain legal and arbitrary substrings are not blocked (`price` is legal for `rice`). Clue syntax remains `[A-Za-z]+(?:[-'][A-Za-z]+)*`.
- Self-votes and eliminated-player votes are always invalid. Vote prompts list only legal targets. Plurality ties and all-abstention rounds use saved seeds. Other terminal outcomes are imposter elimination and parity. There are at most three rounds and 24 logical actions.

## JSON output and one correction per invalid action

Protocol `json-retry-v3` uses OpenRouter `response_format={"type":"json_object"}` for **both** pinned models. ZS/FS request only `{"clue":"word"}` or `{"vote":"P2"}`; the ID here illustrates syntax, not a suggested vote. COT requests a private `rationale` of 2–4 brief sentences (at most 60 words), followed by the clue/vote field. ZS/FS retain the 32-token cap and COT retains 256. Few-shot examples keep the same evidence, answers and order, rendered in JSON. The model/provider choices, sampling parameters and all twelve condition assignments are unchanged.

The selected Groq Llama models support JSON Object Mode, which helps enforce syntax but does not guarantee the fields or game legality. Strict JSON-schema decoding is not available for these selected models. Saved endpoint metadata must advertise `response_format`, and routing still sets `require_parameters=true` and `allow_fallbacks=false`. Sources: [Groq JSON mode and supported models](https://console.groq.com/docs/structured-outputs), [OpenRouter response format](https://openrouter.ai/docs/api_reference/parameters).

The deterministic parser also accepts unambiguous legacy FINAL/bare/action-labeled answers, balanced wrappers, a single trailing period, and a whole-response code fence. JSON may have one answer field (`clue`, `vote`, or `final`) and optional matching action/actor metadata; only COT may include a string rationale. Duplicate keys, alternatives, conflicting metadata, arbitrary prose and truncated responses are rejected. Formatting normalization precedes legality checks. Only the final accepted value becomes public.

Every invalid response—including disclosure, self/eliminated vote, malformed format and truncation—gets **exactly one** stricter completion, subject to the same budget/rate-limit controls. The second request retains the original player-view snapshot, model, technique, examples and sampling settings, with a more explicit output checklist. It is stateless and includes **neither the rejected response nor its rejection reason**: feedback about a rejected guess could reveal the word to the imposter. If the second response also fails, that clue becomes `[pass]` or that vote becomes an abstention. Valid responses receive no correction. API/transport failures pause/retry separately; they never consume a game action as a false invalid response.

Progress distinguishes `initial_invalid`, `corrections` (completed correction responses), `corrected`, final `invalid`, formatting `recovered`, and `transport_retries`. Logs retain both attempts. Retrying changes the research protocol; report first-attempt failure rates and correction success alongside final outcomes. It is not evidence that the original response was valid.

## Diagnostics and fresh run commands

Offline audit (no inference, no modifications to the source run):

```bash
python -m imposter.cli audit-formats --run-id groq-1 --output reports/groq-1-json-retry-audit
```

The report directory contains `summary.json`, `actions.csv`, `reasons.csv`, and `validation_reasons.csv`, grouped by condition/model/technique/role/action. New-run summaries include initial failures, correction successes and the attempt ledger. Reinterpreting older responses under new parsing/guess rules cannot reconstruct changed trajectories, simulate correction responses, or correct old win rates. Historical format-only audit percentages do not predict live JSON/retry reliability.

Start with one pilot game per condition (12 trials), using the existing pinned Groq routes through OpenRouter and `OPENROUTER_API_KEY`:

```bash
python -m imposter.cli run --live --config configs/groq-pinned.json --split pilot --games 1 --run-id groq-json-pilot
python -m imposter.cli audit-formats --run-id groq-json-pilot --output reports/groq-json-pilot
python -m imposter.cli analyze --run-id groq-json-pilot
python -m imposter.cli estimate --run-id groq-json-pilot --games 100
```

Inspect initial/final invalid rates, correction successes, guess wins and estimated costs. After reviewing the pilot, freeze and collect 100 trials per condition (1,200 trials):

```bash
python -m imposter.cli freeze --config configs/groq-pinned.json --games 100 --reviewed --output configs/groq-json-frozen.json
python -m imposter.cli run --live --config configs/groq-pinned.json --freeze configs/groq-json-frozen.json --split evaluation --games 100 --run-id groq-json-main
```

Results go to `runs/groq-json-pilot/` and `runs/groq-json-main/`. The scheduled speaking orders remain balanced (20 placements per position per player for 100 trials); actual speaking counts can be lower when a correct guess ends the trial before later speakers. Old freeze receipts and resumes are incompatible with this rule/prompt/parser change; retain previous runs separately. Resume the new run without changing code/dependencies:

```bash
python -m imposter.cli run --resume --live --run-id groq-json-main
```

The 40% random-elimination reference assumes **no word guesses**; it is not a full baseline for the new guessing rule. Guess wins before any votes have undefined vote accuracy (blank CSV fields), not zero accuracy. Mean per-game accuracy excludes zero-vote games; bootstrap draws without vote opportunities are omitted for vote metrics. Win rates still include these games. `win_reason` distinguishes secret-word guesses, parity and imposter elimination. `rounds_survived` counts completed voting rounds survived; a round-one guess win has zero, while `rounds_played` is one.

## Checkpoints, failures, and costs

Each run has an exclusive process lock and a single synchronous JSONL writer. Records are flushed and fsynced before use. Every response is checkpointed in `attempts.jsonl` **before** parsing/publishing an action. Resume replays completed actions and any durable uncommitted response, reconstructs the game deterministically, and skips completed games. No replacement scenarios are introduced. Partially persisted final JSONL lines are discarded under the lock. An interrupted API call or a crash before a response reaches disk can still cause duplicate billing; its reservation remains in the ledger.

Transport timeouts/connection errors and transient HTTP statuses are retried separately from the single action correction, with bounded attempts, exponential backoff/jitter and Retry-After. The SDK's built-in retries are disabled. Auth/billing/parameter errors, exhausted retries, route mismatches and exhausted budgets pause scheduling. In-flight requests finish and are recorded. An outage never becomes a game pass, vote abstention, or loss. Resume is an explicit new retry opportunity. There is one global API semaphore and a bounded game worker pool; no tasks are created for eliminated players.

Before dispatch, the guard reserves a conservative UTF-8-byte-based input token bound plus chat overhead and the maximum allowed completion tokens. Actual `usage.cost` replaces the reservation when available; otherwise native token counts and verified prices give a separate estimate. Missing usage/cost is **unknown, not zero**; an unresolved attempt retains its reservation. Actual and estimated subtotals are never presented as interchangeable. The local budget is best effort; provider-side limits and account reconciliation remain necessary. The run-wide ledger includes retries and incomplete games; completed-game tables alone do not represent the total bill.

Each validation response is checkpointed before starting a correction. Resume can recover at the initial-response, correction-response or final-action boundary without repeating a completed call. Action-level tokens, cost and latency sum both validation responses; raw response fields and `usage` describe the final response, with individual metadata in `validations.jsonl`. Unknown cost/usage is flagged rather than assumed free. The attempts ledger remains authoritative for transport failures and unfinished actions.

## Output files and analysis

`runs/<run-id>/` contains researcher-private data. Do not feed these logs back into agents or publish private explanations accidentally.

| File | Contents |
|---|---|
| `manifest.json` | Mode/split, config, conditions, hashes, package versions, routing, review receipt |
| `schedule.jsonl` | Saved matched targets, imposter IDs, orders and tie seeds |
| `words.json`, `demonstrations.json` | Frozen bank/demo snapshots |
| `attempts.jsonl` | Before-dispatch reservations, responses, attempt metadata and sanitized transport errors |
| `validations.jsonl` | Durable initial/correction responses: permitted prompt, raw output, rationale, validity/reason and per-response usage/cost |
| `actions.jsonl` | One final outcome per logical action, initial/final validity, correction flags, validation references and aggregate usage/cost |
| `games.jsonl` | Completed outcomes, public rounds, private truth, vote denominators, timings and diagnostics |
| `events.jsonl`, `status.json` | Starts/pauses, progress status, explicit incomplete IDs and run-wide accounting |
| `analysis/conditions.csv` | Counts, Wilson win intervals, game-bootstrap detection intervals, rounds, invalid rates and cost |
| `analysis/contrasts.csv` | All prespecified paired and difference-of-differences contrasts with matched sample sizes |
| `analysis/games.csv`, `actions.csv` | Flat exports for further analysis; detailed arrays serialized as JSON cells |
| `analysis/*diagnostics.csv` | Compliance/latency/usage by role/model/action, rounds and initial position |
| `analysis/missingness.csv`, `report.json` | Planned-vs-completed coverage, labels, methods and full attempt accounting |
| `analysis/*.png`, `*.pdf` | Win rates, detection accuracy and prompting effect intervals |
| `transcripts/sample.json`, `sample.txt` | Fixed-seed stratified researcher transcript samples |

Detection accuracy counts invalid ordinary votes as incorrect. Valid-only accuracy and mean per-game accuracy are separate columns. First-round accuracy has its own interval and paired contrasts. Later-round accuracy is conditional on survival. Rounds survived counts completed rounds after which the imposter remains alive: round-one elimination is **0**, parity victory is **3**. Rounds played ranges from 1 to 3.

Win-rate intervals are binomial Wilson 95% intervals. Detection intervals resample games; contrasts resample the intersection of matched scenario IDs jointly (5,000 seeded bootstrap draws by default), recomputing vote ratios from summed counts. Positive win-rate differences favor the imposter; positive detection differences favor ordinary players. The implementation reports effect sizes and uncertainty, not p-values. Missing conditions produce explicit zero-match contrast rows. Partial runs are labeled PARTIAL; pilot/mock labels persist in outputs. The optional no-invalid-games analysis is a separate, selection-biased sensitivity analysis, not the primary result.

Prompting gains across homogeneous matchups also change opponents, so they are not pure model interactions. Models differ in generation/training as well as scale; use “model identity” or “relative capability,” not causal parameter-count claims. Ordinary-team model changes affect clues and votes, while detector prompting changes votes only. CoT changes generated-token budget as well as instructions. Private explanations are model-produced text, not guaranteed faithful access to internal reasoning. No inference is supported about untested opposing-technique interactions or naive-vs-strategic prompts.

## Code map

`src/imposter/game.py` and `prompts.py` enforce protocol and views; `conditions.py` fixes the design; `trials.py` builds balanced schedules; `inference.py` implements OpenRouter/mock requests and budget handling; `runner.py` and `storage.py` handle bounded execution and recovery; `providers.py` verifies routing/freezes review; `analysis.py` creates statistics/exports/plots; `cli.py` exposes commands. Tests cover isolation, exact conditions, lexical parsing, illegal voting, termination, random baseline, deterministic concurrency, checkpoint replay, cost accounting, routing, retries and analysis. No live smoke or scientific result is claimed by the test suite.

## Implementation verification (2026-11-27)

- Fresh local virtual-environment installation completed; exact dependency versions are saved in `requirements-lock.txt`.
- **38 tests passed**, including partial voting-batch recovery, simultaneous in-flight budget reservations, SDK request formatting, retry classification and freeze validation.
- `runs/mock-final/`: all 12 conditions × 2 scenarios completed (24 games, 526 mock requests). CSV tables, PNG/PDF plots, and transcript exports were generated. Resuming made zero additional requests.
- `runs/mock-pilot-validation/`: all 12 conditions × 1 separate pilot scenario completed; per-model/role/action cost projection export was exercised. All costs are mock zeroes, not live estimates.
- A 50,000-game seeded random-voting simulation returned 40.06% imposter wins; round-specific ordinary voting accuracy was approximately 25.03%, 33.45%, and 49.72%.
- No paid smoke, pilot, or evaluation calls were executed. Actual endpoint availability, latency, pricing and model format reliability remain for the opt-in live pilot. The supplied provider configuration remains unpinned until you select and verify routes.

Provider pinning diagnostics: discovery lists advertised endpoints, including entries
that do not pass our experiment's eligibility policy. The CLI now displays raw
`status`, `eligible_for_pinning`, and `validation_issues` using the same checks as
`pin`. Pass `providers --config YOUR_CONFIG` to check its output cap. Saved inventory
JSON retains the original API fields. `pin` always fetches fresh metadata; it does
not pin from an old `configs/endpoints.json` snapshot.

The saved 2026-11-27 inventory has `deepinfra/fp8` (8B) at status 0 and
`deepinfra/turbo` (70B) at status -2. Both exact tags, model IDs, provider names,
and required sampling parameters match. The 70B status alone fails our explicit
status-0 eligibility rule. We do not infer the meaning of undocumented negative
codes or override them based on uptime percentages. Retry the same pin command
when fresh metadata meets the policy; no alternate route or fallback is selected.
Regression fixtures preserve those two original endpoint records and separately
simulate recovery to status 0 without contacting the inference API.

### Resuming a live run after rate limiting

Live runs use `runs/<run-id>/transport.json`: at most twelve concurrent requests and
at least 0.1 seconds between starts by default. HTTP 429 responses extend one shared cooldown
for all workers, honoring `Retry-After` and increasing the delay after repeated
rate limits. `transport_state.json` persists the cooldown and pacing interval across
process restarts. These are transport controls and can be changed without altering
the frozen experimental prompts, assignments, conditions, or sample size. Inspect
`events.jsonl` for `shared_rate_limit_cooldown` records. Resume the same run with:

```bash
python -m imposter.cli run --resume --live --run-id main
```
