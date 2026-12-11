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

## Hint, private guess, and disclosure-loss protocol (v5)

Imposter clue responses now separate a private guess from the public clue: `{"inferred_secret":"Nemo","clue":"reef"}`. The imposter may name the true secret in `inferred_secret` without losing; only `clue` is published and checked for disclosure. An unknown guess is written as `unknown`. The private field is stored in researcher-only action/validation records, never copied into another player's prompt or public history, and gets no correctness feedback. This applies to ZS, FS and CoT; only CoT also requests a rationale. This is a new protocol, not evidence directly comparable with earlier clue-only runs.

Everyone receives the category. Detectors receive the secret; the imposter receives only a private related hint. The imposter must infer the secret and give associated clues without saying it. A direct lexical disclosure in the imposter's parsed public clue immediately loses, with no retry and no further actions or votes. Private rationale is not a public clue. Detector disclosures remain rejected and hidden, with one correction then a pass. Other invalid actions retain one correction then pass/abstention.

Clues are one English word, except that an imposter may use their exact hint verbatim (including “Late night”, “Nice guy”, and “Talk show”). This fallback is allowed on any clue turn; it does not prevent elimination. Repeated clues remain allowed. Voting stays simultaneous, with no self-votes; plurality ties and all-abstention rounds use the frozen random tie seed. The imposter wins only by surviving to parity.

Disclosure matching ignores case, accents, and punctuation, recognizes single-word plurals/possessives and separated spellings, and matches complete multiword names. Individual words from multiword titles are allowed. Semantic equivalents, nicknames, and translations are not adjudicated. Short secrets such as “Up” and “It” would also match ordinary uses of that word; review these edge cases before freezing a run. There is no semantic LLM judge.

`data/words.csv` transcribes all 180 supplied screenshot pairs across six categories, with `word_id,category,word,hint,split` columns. As a provisional disjoint pilot split, the last five screenshot entries in each category are pilot targets (30 total); the first 25 are evaluation targets (150 total). All pairs retain their supplied hints. Demonstrations have private imposter hints; a demo clue “dunes” was changed to “barren” to avoid exposing the new target Dune.

For each scenario the seeded sampler first chooses one of the six categories uniformly, then a pair uniformly within that category's selected split, **with replacement**. Thus repeats are expected and category counts fluctuate. `--games 100` still creates 100 matched scenarios × 12 conditions = 1,200 games; it does not mean 100 distinct targets. Each sampled scenario, including hint, roles, speaking orders and tie seeds, is reused across all conditions. Short schedules are prefixes of longer schedules for the same seed/split.

Player/seat counterbalancing is unchanged: every five scenarios balance IDs and initial imposter positions; every 25 balance imposter-ID/position combinations. Later rounds exclude eliminated players. Inspect the plan with `python -m imposter.cli plan --games 100`.

For a targeted diagnostic pilot, config `pilot_categories` may list a nonempty subset of category names. The filter is saved in the run config and rejected for evaluation runs. Sampling remains uniform within the selected categories. The 50-game diagnostic config is `configs/groq-hint-v4-pilot50.json` (10 scenarios × C1/C2/C5/C6/C8).

Use a fresh run ID and review/freeze receipt for this protocol. Existing runs retain their original rules and outcomes; do not retrospectively flip their guess wins to losses or pool them with v4. Old frozen receipts cannot authorize the changed protocol. Legacy vocabulary candidate/source files are historical references, not the active bank.

Before a full run, inspect pilot transcripts across all conditions for hint usage, first-seat outcomes, target disclosure, invalid responses and vote ties. Report disclosure losses separately from vote eliminations and parity wins. Zero-vote games have undefined vote accuracy, not zero accuracy. Stratify results by category and starting position; compare conditions using the same sampled scenarios. Hints differ in specificity (for example Reef versus Group), so hint difficulty is part of this protocol, not a controlled constant.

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

Pilot targets are disjoint from the 150 evaluation targets and demonstrations. Pilot runs are never pooled with evaluation. Review `data/words.csv`, `data/demonstrations.json`, `src/imposter/prompts.py`, mechanical invalid-action policy, public vote history, tie rule, provider/precision/prices, costs and sample size. Check latency, refusal/format/truncation rates, and returned route metadata. Do not optimize prompts using evaluation outcomes. Obtain course approval for external inference if your course requires it.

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

# Rebuild the analysis tables, plots, compact paper table, and findings brief
.venv/bin/python scripts/paper_report.py --run-id groq-json-main --bootstrap 20000 --seed 42
```

Changing inference parameters defines a different configuration, not an extra condition in the prespecified matrix. Put final choices into the config before freezing. Custom `--runs-dir` is supported. Shell wrappers in `scripts/` provide equivalent mock, pilot, and final workflows; `run_pilot.sh` and `run_main.sh` perform paid inference when explicitly invoked. All commands exit nonzero when a run pauses or fails.

## Information boundaries and game rules

- `Game` owns private truth; immutable `PlayerView` contains only permitted information. Only ordinary players receive `secret_word`. Other roles, model/condition identities, rejected answers, validation reasons and private explanations never enter another player's context.
- Clues are sequential. Voting uses one frozen transcript for all living players, including corrections. No player sees same-round votes, and eliminated players make no requests.
- The imposter immediately loses on a lexical secret disclosure in their parsed CLUE field, without retry. The terminal clue is recorded; no remaining turns or votes run. Only the imposter receives the private hint.
- Ordinary-player clues must not disclose the word. The moderator blocks the exact word, regular plurals, bank-specific irregular plurals, possessives, hyphenated components, and spelling the word with separators. For example, `tractor`, `tractors`, `tractor's`, `tractor-like` and `t-r-a-c-t-o-r` are blocked for an ordinary player. The publication boundary rechecks accepted clues. This is deterministic lexical validation, not a semantic judge; synonyms remain legal and arbitrary substrings are not blocked (`price` is legal for `rice`). Clue syntax is `[A-Za-z]+(?:[-'][A-Za-z]+)*`, with an exception for the imposter’s exact hint.
- Self-votes and eliminated-player votes are always invalid. Vote prompts list only legal targets. Plurality ties and all-abstention rounds use saved seeds. Other terminal outcomes are imposter elimination and parity. There are at most three rounds and 24 logical actions.

## Earlier pilot-driven few-shot corrections (v4 history)

The first 50-game hint pilot exposed nine malformed completions in C5, including two failures after correction. The model copied the examples' nested `answer` wrapper. Prompt revision `hint-loss-v4-fs-json-v2` stores demonstration answers as exact live JSON objects and renders separate GAME DATA / RESPONSE lines. No `answer` wrapper or legacy FINAL format is shown to the model. The same correction applies to imposter clue and detector vote examples. ZS/FS instructions explicitly name `clue` or `vote` as the single output key.

`groq-hint-v4-pilot50-r2` repeats the original 10 scenarios across C1/C2/C5/C6/C8. `groq-hint-v4-coverage48` checks all twelve conditions on four additional pilot scenarios spanning the remaining categories, including the multiword hint “Late night”. Its seed was selected solely for input coverage, before inference; these are diagnostic pilots, not evaluation data. Frozen source copies are retained under each run's `source/imposter` directory for reproducible audits. Use `scripts/audit_hint_pilot.py` with the matching source on PYTHONPATH to replay checks without inference.

The v5 verification runs are `groq-private-v5-pilot50` and `groq-private-v5-coverage48`, using the same scenarios as their v4 counterparts. The preceding v4-r3 coverage run was interrupted when the private-guess protocol was requested; do not treat it as a completed batch or resume it with v5 code.

## JSON output and one correction per invalid action

Protocol `private-guess-v5` uses OpenRouter `response_format={"type":"json_object"}` for **both** pinned models. ZS/FS request `{"clue":"word"}` for detector clues, `{"inferred_secret":"suspected word or unknown","clue":"word"}` for imposter clues, or `{"vote":"P2"}` for votes; the ID here illustrates syntax, not a suggested vote. COT requests a private `rationale` of 2–4 brief sentences (at most 60 words), followed by the clue/vote field. ZS/FS use a 64-token cap to fit the private guess field; COT retains 256. Few-shot examples keep the same evidence, answers and order, rendered in JSON. The model/provider choices, sampling parameters and all twelve condition assignments are unchanged.

The selected Groq Llama models support JSON Object Mode, which helps enforce syntax but does not guarantee the fields or game legality. Strict JSON-schema decoding is not available for these selected models. Saved endpoint metadata must advertise `response_format`, and routing still sets `require_parameters=true` and `allow_fallbacks=false`. Sources: [Groq JSON mode and supported models](https://console.groq.com/docs/structured-outputs), [OpenRouter response format](https://openrouter.ai/docs/api_reference/parameters).

The deterministic parser also accepts unambiguous legacy FINAL/bare/action-labeled answers, balanced wrappers, a single trailing period, and a whole-response code fence. JSON may have one answer field (`clue`, `vote`, or `final`) and optional matching action/actor metadata; only COT may include a string rationale. Only imposter CLUE responses may include a string `inferred_secret`. Duplicate keys, alternatives, conflicting metadata, arbitrary prose and truncated responses are rejected. Formatting normalization precedes legality checks. Only the final accepted value becomes public, except for the terminal imposter disclosure recorded at game end.

Every nonterminal invalid response—including detector disclosure, self/eliminated vote, malformed format and truncation—gets **exactly one** stricter completion, subject to the same budget/rate-limit controls. The second request retains the original player-view snapshot, model, technique, examples and sampling settings, with a more explicit output checklist. It is stateless and includes **neither the rejected response nor its rejection reason**: feedback about a rejected guess could reveal the word to the imposter. If the second response also fails, that clue becomes `[pass]` or that vote becomes an abstention. Valid responses receive no correction. API/transport failures pause/retry separately; they never consume a game action as a false invalid response.

Progress distinguishes `initial_invalid`, `corrections` (completed correction responses), `corrected`, final `invalid`, formatting `recovered`, and `transport_retries`. Logs retain both attempts. Retrying changes the research protocol; report first-attempt failure rates and correction success alongside final outcomes. It is not evidence that the original response was valid.

## Diagnostics and fresh run commands

Offline audit (no inference, no modifications to the source run):

```bash
python -m imposter.cli audit-formats --run-id groq-1 --output reports/groq-1-json-retry-audit
```

The report directory contains `summary.json`, `actions.csv`, `reasons.csv`, and `validation_reasons.csv`, grouped by condition/model/technique/role/action. New-run summaries include initial failures, correction successes and the attempt ledger. Reinterpreting older responses under new parsing/guess rules cannot reconstruct changed trajectories, simulate correction responses, or correct old win rates. Historical format-only audit percentages do not predict live JSON/retry reliability.

Start with one pilot game per condition (12 trials), using the existing pinned Groq routes through OpenRouter and `OPENROUTER_API_KEY`:

```bash
python -m imposter.cli run --live --config configs/groq-pinned.json --split pilot --games 1 --run-id groq-hint-v4-pilot
python -m imposter.cli audit-formats --run-id groq-hint-v4-pilot --output reports/groq-hint-v4-pilot
python -m imposter.cli analyze --run-id groq-hint-v4-pilot
python -m imposter.cli estimate --run-id groq-hint-v4-pilot --games 100
```

Inspect initial/final invalid rates, correction successes, disclosure losses and estimated costs. After reviewing the pilot, freeze and collect 100 trials per condition (1,200 trials):

```bash
python -m imposter.cli freeze --config configs/groq-pinned.json --games 100 --reviewed --output configs/groq-hint-v4-frozen.json
python -m imposter.cli run --live --config configs/groq-pinned.json --freeze configs/groq-hint-v4-frozen.json --split evaluation --games 100 --run-id groq-hint-v4-main
```

Results go to `runs/groq-hint-v4-pilot/` and `runs/groq-hint-v4-main/`. The scheduled speaking orders remain balanced (20 placements per position per player for 100 trials); actual speaking counts can be lower when a disclosure ends the trial before later speakers. Old freeze receipts and resumes are incompatible with this rule/prompt/parser change; retain previous runs separately. Resume the new run without changing code/dependencies:

```bash
python -m imposter.cli run --resume --live --run-id groq-hint-v4-main
```

The 40% random-elimination reference assumes **no disclosure losses**; it is a voting-only reference. Games ending before any votes have undefined vote accuracy (blank CSV fields), not zero accuracy. Mean per-game accuracy excludes zero-vote games; bootstrap draws without vote opportunities are omitted for vote metrics. Win rates still include these games. `win_reason` distinguishes imposter secret disclosures, parity and imposter elimination; legacy guess wins remain identifiable. `rounds_survived` counts completed voting rounds survived; a round-one disclosure loss has zero, while `rounds_played` is one.

The final renderer revision is `private-guess-v5-stable-demos`. Frozen JSON sorts nested keys, so the renderer explicitly emits `inferred_secret` before `clue` instead of relying on dictionary insertion order. This preserves initial prompt bytes and makes them identical after checkpoint reload. Regression tests cover the serialized demonstration round-trip and a forced restart immediately after a persisted FS validation. `groq-private-v5-coverage48-r2` is the final all-condition check on this revision; earlier v5 run manifests retain their original source hashes.

V5 diagnostic results: 146 completed live games across the 50-game repeat and two 48-game coverage checks, no nonterminal invalid actions, and two correctly enforced public-disclosure losses. Across these runs, 77 correct private guesses were paired with safe public clues. The final 48-game run has no replay or information-boundary audit failures, and 244 automated tests pass. See `reports/private-v5-readiness/summary.json`, `reports/private-v5-readiness/iterations.csv`, and `reports/groq-private-v5-coverage48-r2/harness_audit.json`. These are development checks, not held-out performance results.

## Preparing the full v5 run

`configs/groq-private-v5-main.json` uses the tested v5 prompts, 64/256 output caps, four concurrent requests/workers, all six categories, and an $8 run budget. It has no pilot category filter. After reviewing the v5 pilot reports, create a fresh receipt and run ID:

```bash
python -m imposter.cli plan --config configs/groq-private-v5-main.json --games 100
python -m imposter.cli freeze --config configs/groq-private-v5-main.json --games 100 --reviewed --output configs/groq-private-v5-frozen.json
python -m imposter.cli run --live --config configs/groq-private-v5-main.json --freeze configs/groq-private-v5-frozen.json --split evaluation --games 100 --run-id groq-private-v5-main
```

The pilots do not automatically start the 1,200-game evaluation. The budget guard may pause collection before completion; review pilot cost estimates before freezing. A private hypothesis is now elicited for all imposter-clue conditions, while only CoT elicits an extended rationale. Preserve this distinction in the research methods.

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
| `analysis/paper_summary.csv`, `paper_findings.md` | Compact condition table and data-backed paper findings/limitations |
| `analysis/*.png`, `*.pdf` | Win rates, detection accuracy, prompting effects, and terminal-outcome composition |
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
