"""Render the standalone main-run report and assemble its supplementary files."""
import base64
import html
import json
import zipfile
from pathlib import Path

from audit_private_main import OUT, ROOT, RUN
from figure_private_main import records


def table(headers,rows):
    header="".join(f"<th scope='col'>{h}</th>" for h in headers)
    body="".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>"


def pct(r,key):
    return f"{100*float(r[key]):.1f}"


def ci(r,key):
    return f"{pct(r,key)} <small>[{pct(r,key+'_lo')}, {pct(r,key+'_hi')}]</small>"


def diff(r):
    return f"{100*float(r['difference']):+.1f} <small>[{100*float(r['low']):.1f}, {100*float(r['high']):.1f}]</small>"


def figure(stem,caption):
    png=base64.b64encode((OUT/"figures"/(stem+".png")).read_bytes()).decode()
    return f"<figure><img alt='{html.escape(caption,quote=True)}' src='data:image/png;base64,{png}'><figcaption>{caption} · <a href='figures/{stem}.pdf'>Vector PDF</a></figcaption></figure>"


def finding(n,title,body):
    return f"<article><h3><span class='number'>{n:02d}</span>{title}</h3><p>{body}</p></article>"


def main():
    cs=records("conditions")
    sub=records("subgroups")
    contrasts={(r['comparison'],r['metric']):r for r in records("matched_contrasts")}
    names=["imposter_8B_opponents","imposter_70B_opponents","ordinary_8B_imposter","ordinary_70B_imposter",
           "imposter_FS_8B","imposter_COT_8B","detector_FS_8B","detector_COT_8B",
           "imposter_FS_70B","imposter_COT_70B","detector_FS_70B","detector_COT_70B"]
    labels=["70B imposter vs 8B · ordinary 8B","70B imposter vs 8B · ordinary 70B",
            "70B ordinary vs 8B · imposter 8B","70B ordinary vs 8B · imposter 70B",
            "8B imposter · FS vs ZS","8B imposter · CoT vs ZS","8B detector · FS vs ZS","8B detector · CoT vs ZS",
            "70B imposter · FS vs ZS","70B imposter · CoT vs ZS","70B detector · FS vs ZS","70B detector · CoT vs ZS"]
    contents=[]
    add=contents.append
    add("""<header><p class='eyebrow'>Matched social-deduction experiment</p><h1>Which conditions changed imposter play?</h1>
    <p class='lede'>Groq-hosted Llama models played the same 100 scenarios under 12 conditions. This report compares what each model inferred privately, what its opponents voted, and which team won.</p>
    <p class='meta'>groq-private-v5-main-01 &nbsp;·&nbsp; 1,200 evaluation games &nbsp;·&nbsp; 6 categories &nbsp;·&nbsp; 69 distinct targets</p></header>
    <nav aria-label='Report sections'><a href='#audit'>Integrity</a><a href='#results'>Conditions</a><a href='#comparisons'>Head-to-head</a><a href='#private'>Private inference</a><a href='#subgroups'>Subgroups</a><a href='#cost'>Costs</a><a href='#methods'>Methods &amp; files</a></nav>
    <section id='audit'><h2>Integrity and discrepancies</h2>
    <p><strong>All 1,200 scheduled games passed replay.</strong> The archive contained the run ledgers and snapshots. The harness at Git commit <code>9125765cc68b3b601bd56d975bd6b54bced69c0e</code> matched the manifest’s source fingerprint. The saved schedule, word bank, demonstrations, configuration, prompt source and combined protocol matched their hashes. The saved review receipt covered all 12 conditions and 100 scenarios. Regenerating the schedule from the frozen bank and seed produced the same rows.</p>""")
    add(table(["Check","Observed"],[
        ("Game coverage","100 expected and 100 completed for every condition. All 1,200 scenario–condition IDs appeared exactly once. Zero missing, duplicate or unexpected game IDs."),
        ("Matching","Same target, hint, category, imposter ID, initial seat, all three speaking orders and tie seeds for each scenario across conditions. Four scenarios per imposter-ID × initial-seat combination."),
        ("Action coverage","22,882 unique final actions. There were 11,463 clues and 11,419 votes. Of these, imposters made 2,732 clues and 2,714 votes. Ordinary players made 8,731 clues and 8,705 votes."),
        ("Validation and request IDs","22,885 unique validations. Every action linked to its initial completion and any correction. All 22,920 dispatches had unique attempt IDs and one matching end record. Every successful request linked to one validation."),
        ("Outcome and transcript","Re-parsed every raw validation, checked roles, routes and prompts, and replayed clue order, simultaneous ballots, seeded tie resolution and stopping. All transcripts, winners, reasons, per-round metrics and game action totals agreed."),
        ("Privacy","All 22,885 saved prompt message lists, including correction prompts, matched the reconstructed player views. All 1,200 public transcripts contained only permitted game fields. No private guess or rationale was propagated as game history."),
        ("Final status","Complete, zero incomplete IDs. Four paused games in scenario evaluation-057 (C1, C2, C3, C8) resumed and passed the same replay checks.")
    ]))
    add("""<aside><strong>Operational discrepancies to retain in the paper.</strong> The final status has an empty errors list, while the historical ledger records one HTTP 402 credit error, four pauses and two transport sessions. Thirty-four HTTP 429 responses also occurred. The final pacing counters had reset to zero. The event and attempt ledgers preserve these incidents. The known cost exceeded the pre-run projection by $0.258, and 35 failed requests carried unresolved reservations. No game outcome required repair or exclusion.</aside>
    <p>Twenty-one initially invalid responses comprised 18 terminal imposter disclosures, one ordinary disclosure, one illegal ordinary vote and one malformed imposter clue shape. The last three received one correction each and all succeeded. The 18 terminal clues ended their games immediately. All final ballots were valid. Thirty final actions used format recovery; all final actions parsed as JSON. In particular, the final invalid count measures disclosure losses here.</p></section>
    <section id='results'><h2>Outcomes in all 12 conditions</h2>
    <p>Five players began each game. The ordinary team won by voting out the imposter or when the imposter spoke the target. The imposter won by surviving three eliminations to parity with one ordinary player. Each row below represents the same 100 scenarios. ZS means zero-shot, FS means three demonstrations, and CoT means a requested private rationale.</p>""")
    add(finding(1,"The ordinary team won 64.0% of games.",
        "Imposters reached parity in 432/1,200 games (36.0%, scenario-bootstrap 95% CI 31.1–40.9%). Ordinary teams won 768 (64.0%, 59.1–68.9%). Elimination accounted for 750 games (62.5%, 57.6–67.4%), and public secret disclosure accounted for 18 (1.5%, 0.5–2.8%)."))
    add(table(["ID","Models<br>I / O","Prompts<br>I clue / O vote","Imposter win %<br>[95% CI]","Ordinary win %<br>[95% CI]","Elim.","Discl.","Detector correct / votes","Accuracy %<br>[95% CI]","No vote"],[
        [r["id"],r["imposter_model"]+" / "+r["ordinary_model"],r["imposter_technique"]+" / "+r["detector_technique"],
         ci(r,"imposter_win"),ci(r,"ordinary_win"),r["eliminated"],r["disclosed"],r["correct"]+" / "+r["opps"],ci(r,"vote"),r["no_vote_games"]] for r in cs]))
    add("<p class='note'>Win intervals are Wilson intervals within condition. Each imposter win is a parity win. Elim. and Discl. are ordinary-team victory counts. Vote intervals resample scenarios and preserve all ballots in a game.</p>")
    add(figure("01-condition-outcomes","Figure 1. Outcome composition and opportunity-weighted detector accuracy across all conditions."))
    add(finding(2,"How ballots are weighted changes the detector estimate.",
        "Ordinary players chose the imposter on 2,865/8,705 ballots (32.9%, 95% CI 30.1–35.9%). Giving each of the 1,196 voting games equal weight yields 39.8% (36.1–43.6%). Games with early successful detection can contribute fewer ballots. Four first-round disclosures left no vote opportunity, one each in C1 and C5 and two in C10. These games count toward wins and contribute zero ballots to the accuracy denominator. Valid-vote-only and all-opportunity accuracy coincide."))
    add(finding(3,"Higher late-round accuracy came with fewer legal targets.",
        "Accuracy rose from 28.4% in round one to 45.2% in round three. Uniform choice among other living players would rise from 25% to 50%. Across the observed round mix, uniform legal choice implies 31.2% correct. The observed 32.9% is +1.7 pp above that benchmark (scenario-bootstrap 95% CI −1.4 to +5.0). The round-three estimate lies below that round’s reference rate. The games reaching later rounds are a selected subset, so this sequence cannot establish learning."))
    add(table(["Round","Games reaching round","Games voting","Correct / opportunities","Detector accuracy [95% CI]","Uniform legal target","Eliminations / disclosures / parity"],[
        (r["round"],r["reached"],r["voted"],r["correct"]+" / "+r["opps"],f"{pct(r,'accuracy')}% [{pct(r,'low')}, {pct(r,'high')}]",f"{pct(r,'chance')}%",f"{r['imposter_eliminated']} / {r['imposter_secret_disclosure']} / {r['parity'] or 0}") for r in records("rounds")]))
    add("</section><section id='comparisons'><h2>Which model and prompt changes mattered?</h2><p>Each comparison changes one role’s model or one focal prompt while keeping the other condition assignments fixed. Differences below are in percentage points (pp). A positive vote difference favors ordinary voters. A positive win difference favors the imposter.</p>")
    add(finding(4,"A 70B imposter showed no clear parity advantage.",
        "Under zero-shot prompts, changing the imposter from 8B to 70B changed its win rate by −5 pp against an 8B team and −2 pp against a 70B team. The equal-weight average was −3.5 pp (95% CI −11.0 to +4.0). Opponents’ accuracy rose by 4.3 pp on average (+1.2 to +7.7, exploratory). Changing both roles together (C2 minus C1) yielded +8.7 pp detector accuracy (+3.8 to +13.8) and −6 pp imposter wins (−17 to +5). That comparison combines changes to both teams. The two model identities also differ in Llama generation and training."))
    add(finding(5,"A larger ordinary team had a modest, uncertain voting advantage.",
        "Against an 8B imposter, changing the ordinary team to 70B raised accuracy by 3.6 pp (−1.8 to +9.2). Against a 70B imposter, the difference was +5.2 pp (−0.1 to +10.6). Their equal-weight average was +4.4 pp (+0.3 to +8.6). Resampling the 69 distinct target words widened that interval to −0.4 to +9.2. The corresponding average ordinary-team win difference was +2.5 pp (−6.0 to +11.0). The change affects ordinary clues as well as votes."))
    add(figure("02-model-head-to-head","Figure 2. Matched zero-shot model changes. Each average gives equal weight to the two opposing model identities."))
    add(finding(6,"Few-shot imposter clues made the all-70B detectors less accurate.",
        "C9 detectors identified the imposter on 242/757 ballots (32.0%), compared with 260/695 (37.4%) in C2. The difference was −5.4 pp (pointwise 95% CI −8.9 to −2.2). It persisted with a word-cluster interval (−9.1 to −1.8) and an approximate simultaneous interval across the 24 main comparisons (−10.6 to −0.3). First-round accuracy fell 10.2 pp (−15.5 to −5.5). Parity changed by only +1 pp (−8 to +10). Eleven scenarios switched to an imposter win and ten switched to an ordinary win."))
    add(finding(7,"The same few-shot change played out differently in all-8B games.",
        "C5 minus C1 gave a +3.6 pp detector accuracy difference (−1.1 to +8.2), compared with −5.4 pp in the all-70B matchup. The difference between those prompting effects was −9.0 pp for all-70B minus all-8B (−14.4 to −3.8, pointwise). Both the imposter and its opponents change between homogeneous matchups."))
    add(finding(8,"Detector prompting produced mixed ballot results.",
        "Few-shot detector prompts changed accuracy by +4.9 pp at 8B (about 0.0 to +9.8) and −2.7 pp at 70B (−7.9 to +2.3). CoT changed accuracy by +1.7 pp at 8B and −0.4 pp at 70B. All four simultaneous intervals include zero. C12 had the highest observed ordinary win rate, 74%, yet its vote accuracy was almost identical to C2. Its 11 pp ordinary-win advantage over C2 had a pointwise interval of 0 to +22 pp."))
    add(finding(9,"The experiment did not resolve a win-rate improvement from a single model or prompt change.",
        "All 12 single-change matched win contrasts had 95% intervals reaching or crossing zero. The largest point changes included 8B detector FS (−10 pp imposter wins) and 70B detector CoT (−11 pp). Effects of practical size remain compatible with the data. The observed range of 26–43% imposter wins across conditions does not establish a ranking."))
    add(figure("03-prompt-head-to-head","Figure 3. Changing imposter-clue or detector-vote prompts within homogeneous matchups. Bars show pointwise paired 95% intervals."))
    add(table(["Single change","Difference","Imposter win Δ pp [95% CI]","Detector accuracy Δ pp [95% CI]","Round-one accuracy Δ pp [95% CI]"],[
        [label,contrasts[n,'vote']['conditions'].replace(" "," − "),*[diff(contrasts[n,m]) for m in ("imposter_win","vote","vote_r1")]] for n,label in zip(names,labels)]))
    add(figure("07-few-shot-vs-cot","Supplementary figure. Direct few-shot versus CoT comparisons in each model matchup and focal role."))
    add("""<p class='note'>The supplement also gives direct FS–CoT contrasts, the four source-defined differences of prompting effects between homogeneous matchups, the homogeneous C2–C1 comparison, and equal-weight zero-shot factorial estimates. For the 13 source-defined pairs, requiring a vote opportunity in both games retained 98–100 scenarios and changed the vote difference by less than 0.7 pp in every case.</p></section>
    <section id='private'><h2>What did the imposter infer and reveal?</h2>
    <p>We scored the logged <code>inferred_secret</code> on each final imposter clue action. The primary criterion requires the full normalized target; a sensitivity analysis uses the frozen disclosure matcher. A safe clue is a valid public clue under this game’s lexical rule. Verbatim hint copying measures one observable use of the hint.</p>""")
    add(finding(10,"Imposters named the exact target on 17.4% of clue turns.",
        "All 2,732 turns had a private field. There were 475 normalized exact guesses (95% CI 13.6–21.4%), 588 other non-unknown entries, and 1,669 explicit unknowns (61.1%). Among the 1,063 non-unknown entries, 44.7% matched (37.0–51.9%). At least one exact guess appeared in 292/1,200 games (24.3%, 19.7–29.0%). The broader lexical test matched 503/2,732 (18.4%, 14.6–22.4%). It can count plurals and target mentions in a longer, potentially incorrect answer, such as “Finding Nemo” for “Nemo”."))
    add(finding(11,"Every exact private guess was paired with a safe public clue.",
        "The observed pairing was 475/475 under full-name scoring and 503/503 under the lexical sensitivity rule. Sixteen of the 18 public disclosures carried “unknown” privately. The other two supplied “wheat” for Bread and “big cat” for Tiger. Across nine matched scenarios there were four disclosure losses in round one, ten in round two and four in round three. Zero observed failures after an exact guess do not establish zero future risk."))
    add(finding(12,"The strongest private-guess improvement came from the 70B few-shot imposter.",
        "Exact matches rose from 42/215 clue turns (19.5%) in C2 to 107/239 (44.8%) in C9, a matched +25.2 pp (18.0 to 32.6). On the first clue, where every game contributes once, exact matches rose from 8/100 to 27/100 (+19 pp, +12 to +27). Against 70B imposter CoT, FS had a +28.8 pp all-turn advantage (+21.1 to +36.7). These are measures of elicited answers; the 70B few-shot parity effect remained uncertain."))
    add(finding(13,"CoT changed reported inference differently across matchups.",
        "In all-8B games the imposter’s CoT prompt raised normalized matches from 8.4% to 20.9% (+12.4 pp, +6.3 to +19.1). The share of “unknown” responses fell from 59.9% to 14.0%. In all-70B games CoT yielded 16.0% exact, a −3.5 pp difference from ZS (−10.1 to +2.9). Prompting changes willingness to name a candidate as well as the candidate produced."))
    add(finding(14,"The 70B imposter copied its hint far more often.",
        "The public clue equaled the hint on 369/2,732 turns (13.5%, 11.9–15.1%); all copies were single words. Changing just the zero-shot imposter to 70B increased verbatim copying by an average 32.1 pp (+28.0 to +36.5). When speaking first in round one, 70B imposters copied the hint in 96/120 games (80.0%) and 8B imposters in 1/120 (0.8%), pooling their six conditions apiece. Indirect hint use cannot be counted from exact copies."))
    add(figure("04-private-guesses","Figure 4. Private match, other named answer and explicit unknown shares, alongside public hint-copy rates and pointwise 95% intervals."))
    add(table(["ID","Clue turns","Exact / lexical","Exact % [95% CI]","Unknown","Exact with safe clue","Verbatim hint","Games with any exact guess"],[
        [r["id"],r["clues"],f"{r['exact_n']} / {r['lexical_n']}",ci(r,"exact"),r["unknown_n"],r["safe_exact_n"],r["hint_n"],r["any_exact_n"]] for r in cs]))
    add("""<p class='note'>The 1,902 final actions with rationales were all in the CoT conditions. Only the public clue or vote was passed forward. A solved secret can independently appear in an ordinary player’s assigned secret field, a public disclosure, or a permitted clue. Privacy here refers to what the harness transmitted. Researcher ledgers deliberately retain private fields. The frozen validator checks clue shape and direct lexical disclosure. For multiword targets it allows isolated title words. It cannot determine whether a clue is an English dictionary word or how revealing a legal association was.</p></section>
    <section id='subgroups'><h2>Exploratory differences across scenarios</h2>""")
    add(finding(15,"Category differences were larger for naming the target than for winning.",
        "Food &amp; Drinks yielded 165 exact guesses in 571 turns (28.9%); Famous People &amp; Celebrities yielded 9 in 414 (2.2%). Parity ranged from 32.8% for Movies &amp; Film Franchises to 40.0% for Famous People &amp; Celebrities. All category win intervals overlapped substantially. Each category contains only 15–21 sampled scenarios. Ten of the 18 disclosures occurred in Christmas &amp; Holiday Traditions."))
    add(finding(16,"Speaking last coincided with better first guesses and fewer wins.",
        "Round-one exact guesses were 3/240 (1.3%) for seat one and 44/240 (18.3%) for seat five. Fifth-seat imposters won 62/240 games (25.8%, 17.5–34.6%) versus 95/240 for first seat (39.6%, 28.3–51.2%). Every seat had 20 scenarios and all player labels were balanced. The same scenario was never replayed at a different seat, so word difficulty and other scenario features remain possible contributors."))
    add(figure("05-scenario-subgroups","Figure 5. Category and initial-seat variation in parity and first-clue inference. Parentheses give the number of distinct scenarios."))
    add(table(["Subgroup","Scenarios / games","Parity / elim. / discl.","Imposter win % [95% CI]","Vote accuracy % [95% CI]","Exact private % [95% CI]"],[
        [(r['group'] if r['grouping']=="category" else "Seat "+r["group"]),r['scenarios']+" / "+r['games'],
         f"{r['wins']} / {r['eliminated']} / {r['disclosed']}",ci(r,"imposter_win"),ci(r,"vote"),ci(r,"exact")]
        for r in sub if r["grouping"] in ("category","initial_imposter_position")]))
    add(finding(17,"The player label P5 was associated with a large disadvantage.",
        "When the imposter was P5 it reached parity in 14/240 games (5.8%, 2.1–10.8%); P4 reached parity in 120/240 (50.0%, 39.6–60.0%). In all-8B zero-shot games, 237/317 eligible first-round ordinary ballots selected P5 (74.8%, uniform-choice reference 25%). In all-70B games this share was 46.3% under ZS and 20.3% under detector CoT. The schedule balanced label against seat. However, each label had a different scenario set, the legal-target list was sorted, and two of three detector demonstrations voted P5. A label-permutation experiment would be needed to disentangle these features."))
    add(figure("06-player-labels","Figure 6. First-round target choices by detector prompt and parity by imposter ID. Each target’s denominator excludes voters who cannot select themselves."))
    add("""</section><section id='cost'><h2>Transport and cost reconciliation</h2>""")
    add(finding(18,"Known charges ran 4.2% above the pre-run projection.",
        "The completed-action forecast was $6.16970325. Known main-run charges were $6.42735495, a difference of +$0.25765170. The 35 failed requests retained $0.08330216 in reservations. Including them gives $6.51065711 in guard spend, leaving $1.48934289 under the $8 cap. No additional token-priced estimates were booked. Only a provider invoice can settle the unknown charges."))
    add("""<p>Of 22,920 dispatches, 22,885 returned validation completions. The other 35 comprised 34 shared-pool HTTP 429s (33 on 70B and one on 8B) and one 8B HTTP 402 associated with OpenRouter credits. There were 34 scheduled transport retries and one additional dispatch on resume after the 402. Thus the 38 dispatches beyond the 22,882 game actions comprise 35 transport re-dispatches plus three corrective completions. Recorded completions consumed 20,089,421 input tokens and 363,024 output tokens. The largest positive condition forecast error was C9 (+$0.152); the largest negative was C10 (−$0.053).</p>""")
    add(table(["Condition","Projected $","Known actual $","Actual − projected $","Unknown reserve $"],[
        [r["condition"],f"{float(r['projected']):.4f}",f"{float(r['actual']):.4f}",f"{float(r['difference']):+.4f}",f"{float(r['unknown_reserve']):.4f}"] for r in records("costs")]))
    add("""<p class='note'>The forecast was prepared from four pilot scenarios per condition and excluded ambiguous retry charges. Only the saved forecast is used here. Every observed outcome, ballot, action and charge in this report comes from the new evaluation.</p></section>
    <section id='methods'><h2>Methods, scope and reproducibility</h2>
    <h3>Protocol</h3><p>The saved bank contains 150 evaluation targets and 30 pilot targets. The schedule sampled a category uniformly, then a target–hint pair uniformly within that category, with replacement. One draw defined a matched block of 12 games. The 100 scenarios contained 69 unique word IDs across six categories. The two models were Groq-hosted Llama 3.1 8B Instruct and Llama 3.3 70B Instruct. Players shared a category and public history; ordinary players received the target, and the imposter received a related private hint. Actors acted in isolated contexts. Ordinary clues and imposter votes always used ZS. CoT requested a private rationale and raised the completion cap from 64 to 256 tokens. Temperature was 0.6 and top-p was 0.95.</p>
    <h3>Uncertainty and estimands</h3><p>Within a condition, team-win intervals use the Wilson method over 100 games. For ratios, pooled summaries, and matched differences, we resampled scenario IDs 10,000 times with replacement (seed 20261211), carrying all conditions, actions and ballots together and recomputing each ratio. Intervals are the 2.5th and 97.5th percentiles. The main vote metric is total correct ordinary ballots divided by all ordinary opportunities. The mean-game metric gives equal weight to each game that held a vote. First-round votes give each voting game four ballots; late-round estimates condition on survival. Pooled rates describe the run’s equal allocation to conditions.</p>
    <p>The 12 single-change contrasts come from the frozen source. We added an approximate simultaneous 95% band across the 12 contrasts × the two endpoints (imposter wins and vote accuracy). It uses the 95th percentile of the maximum absolute centered bootstrap deviation scaled by each contrast’s bootstrap standard deviation. Only the C9–C2 vote difference excluded zero in that family. The other intervals, including first-round, private-guess, subgroup, direct FS–CoT and averaged factorial analyses, are pointwise. The word-cluster sensitivity resamples all occurrences of each of the 69 target IDs together. Sparse or invariant subgroups can produce degenerate empirical intervals. All-safe pairings are reported as observed counts.</p>
    <p>Exact private scoring applies Unicode decomposition, case folding, and removal of non-alphanumeric marks before requiring full-string equality. The broader sensitivity uses the source’s public disclosure function on the private guess without altering the game outcome. Both are automatic measures and can miss valid aliases or semantic matches. The scoring unit is the final clue action. One nonterminal imposter-clue correction replaced an invalid first response; counting both would over-represent that turn. All-turn estimates give more weight to games reaching more rounds. The first-clue estimates avoid that exposure difference.</p>
    <h3>Interpretation limits</h3><p>Each scenario–condition cell has one live game. Remote sampling was nondeterministic. Precision is primarily limited by 100 matched scenarios, repeated words and correlated players. Category, seat and player-ID associations compare different scenario sets. They are exploratory, as are explanations for why a prompt changed votes. Hints were always present, so a causal hint benefit is unidentified. There were no mixed-size prompt treatments, simultaneous FS or CoT changes to both roles, human players, or randomized relabelings of the same scenario. Results describe these model versions, prompts, rules and serving conditions. A team can win through a plurality, a seeded tie, or public disclosure, so its win rate measures something different from individual ballot accuracy. The moderator used the saved tie seeds in 538 of 2,714 voting rounds.</p>
    <h3>Supporting files</h3>
    <p>The report embeds all seven figures. The following files give full-precision values, denominators and uncertainty intervals.</p><ul>
    <li><a href='figures.pdf'>Seven figures in one vector PDF</a> · publication-size PNG and individual PDF files are in <code>figures/</code>.</li>
    <li><a href='tables/conditions.csv'>Condition outcomes and private-field estimates</a> · <a href='tables/matched_contrasts.csv'>Matched contrasts, simultaneous intervals and word sensitivity</a>.</li>
    <li><a href='tables/subgroups.csv'>Category, seat and label results</a> · <a href='tables/vote_target_ids.csv'>Eligible votes by target</a> · <a href='tables/rounds.csv'>Round totals</a>.</li>
    <li><a href='tables/both_voted_sensitivity.csv'>Vote-opportunity sensitivity</a> · <a href='tables/costs.csv'>Forecast reconciliation</a> · <a href='tables/scenario_games.csv'>One row per matched game</a>.</li>
    <li><a href='audit.json'>Machine-readable integrity checks, pause details and spending ledger totals</a>.</li></ul>
    <p>To reproduce from the project root with the project environment active, restore this run from <code>runs.zip</code> if needed. Use the source matching the manifest. The only external benchmark read is the saved cost forecast at <code>runs/groq-private-v5-coverage48-r2/pilot_cost_projection.csv</code>. Execute the scripts in order.</p>
    <pre>python scripts/audit_private_main.py
python scripts/analyze_private_main.py
python scripts/figure_private_main.py
python scripts/report_private_main.py</pre></section>""")
    css="""
    *{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#fafaf7;color:#1b303e;font:16px/1.57 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
    main{max-width:1160px;margin:auto;background:#fff;padding:38px clamp(20px,5vw,76px) 70px}header{border-top:6px solid #176f63;padding:30px 0 15px}
    h1,h2,h3,p{margin:0 0 13px}h1,h2{font-family:Georgia,'Times New Roman',serif;font-weight:normal;line-height:1.11}h1{font-size:clamp(39px,5vw,68px);max-width:890px}
    h2{font-size:clamp(29px,3.5vw,43px);margin-top:10px;margin-bottom:19px}h3{font-size:20px;line-height:1.3;margin-top:19px}.eyebrow,.meta{font-size:13px;letter-spacing:.035em;color:#34675e;font-weight:650}.lede{font-size:21px;max-width:860px;line-height:1.45}
    nav{display:flex;flex-wrap:wrap;gap:5px 22px;border-block:1px solid #aabfb8;padding:13px 0}a{color:#12655e;text-underline-offset:3px}nav a{font-weight:650;font-size:14px}
    section{border-bottom:1px solid #bbc9c6;padding:32px 0 22px}section>p,article p{max-width:90ch}article{margin:22px 0}article h3{display:flex;gap:14px;align-items:baseline;margin-bottom:7px}.number{font:600 16px ui-monospace,monospace;color:#167262}
    aside{border-left:4px solid #bd723c;padding:14px 18px;background:#faf2e8;margin:18px 0}.scroll{overflow-x:auto;margin:18px 0}table{width:100%;border-collapse:collapse;font-size:14px;line-height:1.4;font-variant-numeric:tabular-nums}
    th,td{padding:8px 9px;text-align:right;vertical-align:top;border-bottom:1px solid #dce4e2}th{background:#eaf1ed;color:#22443e}th:first-child,td:first-child{text-align:left}
    td small{font-size:12px;white-space:nowrap;color:#526472}#audit table td{text-align:left}#audit table td:first-child{font-weight:600;width:21%}.note,figcaption{font-size:14px;color:#50626b}
    figure{margin:24px 0;border-block:1px solid #d3dfda;padding:10px 0 14px}figure img{width:100%;display:block}figcaption{margin-top:8px}pre,code{font-family:ui-monospace,monospace;font-size:.9em;overflow-wrap:anywhere}pre{padding:16px;background:#edf3ef;white-space:pre-wrap}li{margin:6px 0}
    @media(max-width:700px){main{padding:20px 16px}th,td{padding:6px}.scroll{font-size:13px}table{min-width:640px}#audit table{min-width:unset}.lede{font-size:18px}}
    @media print{body,main{background:white;padding:0;font-size:10pt}nav{display:none}figure,article,tr,aside{break-inside:avoid}h2,h3{break-after:avoid}section{padding:12px 0}.scroll{overflow:visible}table{font-size:8pt}td small{font-size:7pt}figure{max-width:17cm}a{color:inherit}.lede{font-size:14pt}}
    """
    page="<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Which conditions changed imposter play? | Matched evaluation</title><style>"+css+"</style></head><body><main>"+"".join(contents)+"</main></body></html>"
    (OUT/"report.html").write_text(page)
    scripts=["audit_private_main.py","analyze_private_main.py","figure_private_main.py","report_private_main.py"]
    with zipfile.ZipFile(OUT/"research-package.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in [OUT/"report.html",OUT/"figures.pdf",OUT/"audit.json",*sorted((OUT/"tables").glob("*.csv")),*sorted((OUT/"figures").glob("*"))]:
            z.write(p,p.relative_to(OUT))
        for name in scripts:z.write(ROOT/"scripts"/name,"scripts/"+name)


if __name__=="__main__":
    main()
