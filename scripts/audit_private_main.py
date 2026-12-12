"""Offline reconciliation of the private-v5 main run against its frozen moderator."""
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from math import isclose
from pathlib import Path

from imposter.conditions import CONDITIONS
from imposter.game import Game, Parsed, parse_response, discloses_target
from imposter.prompts import build_prompt, validate_demos
from imposter.runner import code_hash, game_summary, protocol_hash
from imposter.storage import accounting, read_jsonl
from imposter.trials import digest, make_schedule

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/groq-private-v5-main-01"
OUT = ROOT / "reports" / RUN.name


def audit():
    def read(name):
        return json.loads((RUN / (name + ".json")).read_text())

    def rows(name):
        return read_jsonl(RUN / (name + ".jsonl"))

    failures = defaultdict(list)
    checks = Counter()

    def check(label, ok, item="run"):
        checks[label] += 1
        if not ok:
            failures[label].append(item)

    def index(items, key):
        lookup = {r[key]: r for r in items}
        check("unique_" + key, len(items) == len(lookup))
        return lookup

    m, status, words, demos = map(read, ("manifest", "status", "words", "demonstrations"))
    cfg = m["config"]
    schedule = rows("schedule")
    scenarios = index(schedule, "scenario_id")
    games = index(rows("games"), "game_id")
    actions = index(rows("actions"), "action_id")
    vals = index(rows("validations"), "validation_id")
    attempts, events = rows("attempts"), rows("events")
    for key, actual in {
        "code_hash": code_hash(), "schedule_hash": digest(schedule), "config_hash": digest(cfg),
        "word_bank_hash": digest(words), "demonstrations_hash": digest(demos),
        "prompt_hash": digest((ROOT / "src/imposter/prompts.py").read_text()),
        "protocol_hash": protocol_hash(cfg, words, demos)
    }.items():
        check(key, m[key] == actual)
    validate_demos(demos)
    check("demo_separation", all(not discloses_target(json.dumps(demos), w["word"]) for w in words))
    check("schedule_regeneration", make_schedule(words, m["split"], m["games_per_condition"], cfg["seed"]) == schedule)
    check("conditions", m["conditions"] == [c.to_dict() for c in CONDITIONS.values()])
    check("receipt", m["review_receipt"]["protocol_hash"] == m["protocol_hash"] and
          m["review_receipt"]["games_per_condition"] == len(schedule) == m["games_per_condition"] and
          m["review_receipt"]["conditions"] == list(CONDITIONS) and m["review_receipt"]["author_reviewed"])
    planned = {f"{m['run_id']}/{s}/{c}" for s in scenarios for c in CONDITIONS}
    check("planned_game_ids", planned == set(games))
    by_game = defaultdict(list)
    for a in actions.values():
        by_game[a["game_id"]].append(a)
    check("action_game_ids", set(by_game) == planned)
    check("validation_coverage", Counter(vid for a in actions.values() for vid in a["validation_ids"]) ==
          Counter(vals.keys()))
    starts, ends = [[a for a in attempts if a["event"] == kind] for kind in ("start", "end")]
    si, ei = index(starts, "attempt_id"), index(ends, "attempt_id")
    check("attempt_pairs", si.keys() == ei.keys() and len(starts) + len(ends) == len(attempts))
    completed = [e for e in ends if e.get("response")]
    check("successful_request_per_validation", Counter(e["action_id"] for e in completed) == Counter(vals.keys()))
    errors = [e for e in ends if not e.get("response")]
    for e in ends:
        vid = e["action_id"]  # Attempt ledger uses the validation request ID.
        v = vals[vid]
        start = si[e["attempt_id"]]
        check("request_identity", all(start[k] == e[k] for k in ("action_id","game_id","model","prompt_hash","technique"))
              and all(v[k] == e[k] for k in ("game_id","model","prompt_hash","technique")), vid)
        if e.get("response"):
            check("validation_response", all(v[k] == x for k,x in e["response"].items()), vid)
    for gid, g in games.items():
        check("game_identity", gid == f"{m['run_id']}/{g['scenario_id']}/{g['condition']}", gid)
        s = scenarios[g["scenario_id"]]
        state = Game(s)
        cond = CONDITIONS[g["condition"]]
        votes = {}
        aa = by_game[gid]
        for a in aa:
            aid, pid, kind = a["action_id"], a["player"], a["action"]
            check("action_identity", aid == f"{gid}/r{state.round}/{kind}/{pid}" and a["round"] == state.round
                  and a["scenario_id"] == s["scenario_id"] and a["condition"] == cond.id, aid)
            view = state.view(pid)
            model, tech = cond.assignment(view.role, kind)
            check("assignment", a["role"] == view.role and (a["model"],a["technique"]) == (model,tech), aid)
            parsed = None
            for i,vid in enumerate(a["validation_ids"]):
                v = vals[vid]
                check("validation_identity", vid == (aid if i==0 else aid+"/correction-1") and
                      v["validation_attempt"] == i and all(v[k] == a[k] for k in
                      ("action_id","game_id","scenario_id","condition","action","role","player","model","technique","round")),vid)
                check("route", v["requested_model"] == v["returned_model"] == cfg["routes"][model]["model"]
                      and v["provider"] == cfg["routes"][model]["provider_name"], vid)
                expected = build_prompt(view, kind, tech, demos, correction=bool(i))
                check("validation_prompt", v["prompt"] == expected and v["prompt_hash"] == digest(expected), vid)
                if i == 0:
                    check("action_prompt", a["prompt"] == expected and a["prompt_hash"] == digest(expected), aid)
                data = json.loads(v["prompt"][1]["content"])
                keys = {"action","player_id","active_players","category","round","speaking_order","public_history",
                        "hint" if view.role=="imposter" else "secret_word"}
                if kind=="VOTE":
                    keys.add("legal_vote_targets")
                check("context_allowlist", set(data)==keys and not any(
                    k in json.dumps(data["public_history"]) for k in ('"rationale":','"inferred_secret":')),vid)
                parsed = parse_response(v["raw_response"],tech,kind,pid,state.active,s["word"],v["finish_reason"],
                                        role=view.role,hint=view.hint)
                check("parse_replay", all(v[k]==x for k,x in asdict(parsed).items()),vid)
                if i==0:
                    check("correction_rule",len(a["validation_ids"]) == (2 if not parsed.valid and not parsed.terminal_loss else 1)
                          and a["initial_valid"]==parsed.valid and a["initial_reason"]==parsed.reason, aid)
            check("final_action", all(a[k]==x for k,x in asdict(parsed).items()) and a["final_prompt_hash"]==v["prompt_hash"]
                  and len(a["validation_ids"])==a["validation_attempt_count"] and
                  a["correction_attempted"]==bool(i) and a["correction_succeeded"]==(bool(i) and parsed.valid), aid)
            if kind=="CLUE":
                state.add_clue(pid, parsed)
            else:
                check("vote_batch", len(state.clues)==len(state.active) and pid not in votes, aid)
                votes[pid] = parsed.value if parsed.valid else None
                if len(votes)==len(state.active):
                    state.resolve(votes)
                    votes = {}
        rebuilt = game_summary(state, aa, gid, cond.id, 0)
        for k,v in rebuilt.items():
            if k in ("completed_at","duration_seconds_this_session","error_metadata"):
                continue
            check("game_"+k, isclose(v,g[k],rel_tol=1e-10) if isinstance(v,float) else v==g[k],gid)
        for r in g["rounds"]:
            keys={"round","clues","votes","tie","eliminated"}
            if r.get("termination"): keys.update(("termination","discloser"))
            check("transcript_allowlist", set(r)==keys and all(set(c)=={"player","clue"} for c in r["clues"]),gid)
    accounts = accounting(attempts)
    expected_status = dict(accounts, completed=len(games), planned=len(planned), incomplete_game_ids=sorted(planned-games.keys()),
                           status="complete",initial_invalid_actions=sum(not a["initial_valid"] for a in actions.values()),
                           final_invalid_actions=sum(not a["valid"] for a in actions.values()),
                           correction_attempts=len(vals)-len(actions), correction_successes=sum(a["correction_succeeded"] for a in actions.values()))
    for k,v in expected_status.items():
        check("status_"+k, status[k]==v)
    pauses = [r for r in events if r["event"]=="game_paused"]
    for gid,g in games.items():
        check("pause_history", g["error_metadata"] == [e for e in pauses if e["game_id"]==gid], gid)
    out = dict(run=m["run_id"], commit=m["git_commit"],checks=dict(checks), failures=dict(failures),
               counts=dict(games=len(games),actions=len(actions),validations=len(vals),attempt_starts=len(starts),
                           attempt_ends=len(ends), scenarios=len(schedule),unique_targets=len({s["word_id"] for s in schedule})),
               status=status, events=dict(Counter(e["event"] for e in events)), pauses=pauses,
               http_errors=dict(Counter(e.get("http_status") for e in errors)),
               errors_by_model=dict(Counter(f"{e['http_status']} {e['model']}" for e in errors)),
               initial_invalid=dict(Counter(a["initial_reason"] for a in actions.values() if not a["initial_valid"])),
               nonterminal_corrections=[{k:a[k] for k in ("action_id","role","initial_reason","correction_succeeded")} for a in actions.values() if a["correction_attempted"]],
               recovered_formats=sum(a["format_recovered"] for a in actions.values()),
               rationale_fields=sum(bool(a["rationale"]) for a in actions.values()),
               tokens={k:sum(v[k] for v in vals.values()) for k in ("input_tokens","output_tokens")},
               ledger=accounts)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["counts"], dict(failures))
    if failures: raise ValueError("Audit discrepancies. Inspect audit.json before analysis.")


if __name__=="__main__":
    audit()
