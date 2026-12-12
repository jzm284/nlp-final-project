"""Build aggregate tables without writing raw prompts, rationales or guesses."""
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from audit_private_main import ROOT, RUN, OUT
from imposter.analysis import csv_write, wilson
from imposter.conditions import CONDITIONS, PAIRWISE, DIFFERENCES
from imposter.game import discloses_target
from imposter.storage import read_jsonl

SAMPLES, SEED = 10000, 20261211
TABLES = OUT / "tables"


def normalized(value):
    return "".join(c for c in unicodedata.normalize("NFKD", value.casefold()) if c.isalnum())


@lru_cache(maxsize=None)
def weights(n):
    # Counts of sampled IDs; identical weights for every condition in a contrast.
    return np.random.default_rng(SEED).multinomial(n, np.full(n,1/n), size=SAMPLES).astype(float)


def draws(num, den):
    w = weights(len(num))
    a, b = w @ num, w @ den
    return np.divide(a,b,where=b>0,out=np.full_like(a,np.nan))


def bounds(values):
    return np.nanquantile(values,[.025,.975]) if np.any(np.isfinite(values)) else (None,None)


METRICS = {
    "imposter_win":("wins","games"), "ordinary_win":("ordinary","games"),
    "elimination":("eliminated","games"), "disclosure":("disclosed","games"),
    "vote":("correct","opps"), "excess_over_uniform":("excess_correct","opps"), "vote_r1":("r1_correct","r1_opps"),
    "game_vote":("game_acc","voting_games"),"exact":("exact_n","clues"),
    "lexical":("lexical_n","clues"), "unknown":("unknown_n","clues"),
    "hint":("hint_n","clues"), "r1_hint":("r1_hint_n","games"),
    "r1_exact":("r1_exact_n","games"), "any_exact":("any_exact_n","games"),
    "safe_given_exact":("safe_exact_n","exact_n"), "exact_given_named":("exact_n","named_n"),
}


def observations():
    games=read_jsonl(RUN/"games.jsonl")
    by_game={}
    for g in games:
        votes=g['vote_opportunities']
        row=dict(games=1,wins=int(g['winner']=='imposter'),ordinary=int(g['winner']=='ordinary'),
                 eliminated=int(g['win_reason']=='imposter_eliminated'),disclosed=int(g['win_reason']=='imposter_secret_disclosure'),
                 correct=g['correct_votes'],opps=votes,r1_correct=g['first_round_correct'],r1_opps=g['first_round_opportunities'],
                 voting_games=int(votes>0),game_acc=g['correct_votes']/votes if votes else 0,
                 cost=g['actual_cost_usd'],action_n=g['total_actions'], validation_n=g['validation_attempts'],
                 clue_actions=g['clue_actions'],vote_actions=g['vote_actions'],rationale_n=0, multiword_hint_n=0,
                 exact_n=0,lexical_n=0,unknown_n=0,named_n=0,hint_n=0,r1_hint_n=0,r1_exact_n=0,any_exact_n=0,
                 safe_exact_n=0,safe_lexical_n=0,private_fields=0,clues=0,unknown_loss=0)
        expected = sum(m["vote_opportunities"]/(5-m["round"]) for m in g["round_metrics"])
        row["uniform_expected_correct"] = expected
        row["excess_correct"] = row["correct"] - expected
        g["counts"]=row
        by_game[g["game_id"]]=g
    for line in (RUN/"actions.jsonl").open():
        a=json.loads(line)
        g=by_game[a['game_id']]
        r=g['counts']
        r["rationale_n"]+=bool(a['rationale'])
        if a["role"]!="imposter" or a["action"]!="CLUE": continue
        guess=a['inferred_secret'] or ''
        exact=normalized(guess)==normalized(g["word"])
        lexical=discloses_target(guess,g['word'])
        hint=g["hint"].casefold()==(a["value"] or "").casefold()
        unknown=guess.strip().casefold()=="unknown"
        r['clues']+=1
        r['exact_n']+=exact
        r['lexical_n']+=lexical
        r['private_fields']+=bool(guess.strip())
        r['unknown_n']+=unknown
        r['named_n']+=bool(guess.strip()) and not unknown
        r['safe_exact_n']+=a['valid'] and exact
        r['safe_lexical_n']+=a['valid'] and lexical
        r['hint_n']+=hint
        r['multiword_hint_n']+=hint and ' ' in g['hint']
        r['r1_hint_n']+=hint and a['round']==1
        r['r1_exact_n']+=exact and a['round']==1
        r['any_exact_n']=max(r['any_exact_n'],int(exact))
        r['unknown_loss']+=unknown and a['terminal_loss']
    return games


def by_scenario(group):
    agg=defaultdict(Counter)
    for g in group:
        agg[g["scenario_id"]].update(g["counts"])
    return [agg[s] for s in sorted(agg)]


def arrays(cs, metric):
    a,b=METRICS[metric]
    return np.array([r[a] for r in cs],float), np.array([r[b] for r in cs],float)


def summary(group, label, level):
    cs=by_scenario(group)
    sums=Counter()
    for r in cs: sums.update(r)
    row=dict(grouping=level,group=label,scenarios=len(cs),**sums)
    row['no_vote_games']=sums['games']-sums['voting_games']
    for m in METRICS:
        a,b=arrays(cs,m)
        row[m]=float(a.sum()/b.sum()) if b.sum() else None
        if m == "safe_given_exact" and np.array_equal(a,b):
            lo,hi=None,None  # No observed failures; the empirical bootstrap is degenerate.
        elif level=="condition" and m in ("imposter_win","ordinary_win","disclosure","elimination","r1_exact","any_exact"):
            lo,hi=wilson(a.sum(),b.sum())
        else:
            lo,hi=bounds(draws(a,b))
        row[m+"_lo"],row[m+"_hi"]=lo,hi
    return row


def main():
    audit=json.loads((OUT/"audit.json").read_text())
    if audit['failures']: raise ValueError("Audit must pass before analysis")
    games=observations()
    TABLES.mkdir(parents=True,exist_ok=True)
    conditions=[]
    by_cond={}
    for cid,c in CONDITIONS.items():
        group=[g for g in games if g['condition']==cid]
        by_cond[cid]=by_scenario(group)
        conditions.append(dict(**c.to_dict(),**summary(group,cid,"condition")))
    csv_write(TABLES/"conditions.csv",conditions)
    sub=[summary(games,"All conditions","all")]
    for key in ('category','initial_imposter_position','imposter_id'):
        for val in sorted({g[key] for g in games}):
            sub.append(summary([g for g in games if g[key]==val],val,key))
    for model in ['8B','70B']:
        for pos in range(1,6):
            group=[g for g in games if CONDITIONS[g['condition']].imposter_model==model and g['initial_imposter_position']==pos]
            sub.append(summary(group,f"{model} seat {pos}","imposter_model_seat"))
    csv_write(TABLES/"subgroups.csv",sub)

    contrasts=list(PAIRWISE)+list(DIFFERENCES)+[
        ("imposter_FS_minus_COT_8B","C5","C6"),("imposter_FS_minus_COT_70B","C9","C10"),
        ("detector_FS_minus_COT_8B","C7","C8"),("detector_FS_minus_COT_70B","C11","C12"),
        ("average_imposter_size_ZS","C4","C1","C2","C3"),("average_ordinary_size_ZS","C3","C1","C2","C4"),
        ("size_interaction_ZS","C2","C3","C4","C1")]
    store={}
    def estimates(c,m):
        if (c,m) not in store:
            a,b=arrays(by_cond[c],m)
            store[c,m]=(a.sum()/b.sum(),draws(a,b))
        return store[c,m]
    results=[]
    primary=[]
    for name,*ids in contrasts:
        coeff=[1,-1] if len(ids)==2 else ([.5,-.5,.5,-.5] if name.startswith("average") else [1,-1,-1,1])
        for m in ("imposter_win","vote","vote_r1","elimination","disclosure","exact","r1_exact","any_exact","hint"):
            terms=[estimates(c,m) for c in ids]
            effect=sum(x*t[0] for x,t in zip(coeff,terms))
            samples=sum(x*t[1] for x,t in zip(coeff,terms))
            lo,hi=bounds(samples)
            record=dict(comparison=name,conditions=" ".join(ids),weights=" ".join(map(str,coeff)),metric=m,scenarios=100,
                        difference=effect,low=lo,high=hi,simultaneous_low=None,simultaneous_high=None)
            results.append(record)
            if (name in [e[0] for e in PAIRWISE] and name!="homogeneous_descriptive" and m in ("imposter_win","vote")):
                primary.append((record,samples))
    # Approximate simultaneous confidence bands for the 12 one-change contrasts x two endpoints.
    max_z=np.max([np.abs((d-r['difference'])/d.std(ddof=1)) for r,d in primary],axis=0)
    crit=np.quantile(max_z,.95)
    for r,d in primary:
        width=crit*d.std(ddof=1)
        r['simultaneous_low'],r['simultaneous_high']=r['difference']-width,r['difference']+width
    # Stress-test repeated target draws by resampling entire word-ID clusters.
    word_rows = {}
    for cid in CONDITIONS:
        grouped = defaultdict(Counter)
        for g in games:
            if g["condition"] == cid:
                grouped[g["word_id"]].update(g["counts"])
        word_rows[cid] = [grouped[k] for k in sorted(grouped)]
    cached = {}
    for r in results:
        ids = r["conditions"].split()
        for cid in ids:
            key = cid, r["metric"]
            if key not in cached:
                cached[key] = draws(*arrays(word_rows[cid], r["metric"]))
        d = sum(float(k)*cached[cid,r["metric"]] for cid,k in zip(ids,r["weights"].split()))
        r["word_cluster_low"],r["word_cluster_high"] = bounds(d)
    csv_write(TABLES/"matched_contrasts.csv",results)
    # Retain all 100 scenarios in primary contrasts; condition on both voting only for sensitivity.
    paired=[]
    for name,l,r in PAIRWISE:
        left,right=by_cond[l],by_cond[r]
        mask=[i for i in range(len(left)) if left[i]['opps'] and right[i]['opps']]
        arr=[arrays([group[i] for i in mask],"vote") for group in (left,right)]
        d=[a.sum()/b.sum() for a,b in arr]
        lo,hi=bounds(draws(*arr[0])-draws(*arr[1]))
        paired.append(dict(comparison=name,scenarios=len(mask),difference=d[0]-d[1],low=lo,high=hi))
    csv_write(TABLES/"both_voted_sensitivity.csv",paired)
    # First-round target preferences; only ordinary voters eligible to select the named ID.
    ids_table = []
    for cid in CONDITIONS:
        group = sorted((g for g in games if g["condition"]==cid), key=lambda g:g["scenario_id"])
        for target in ["P1","P2","P3","P4","P5"]:
            num,den=[],[]
            for g in group:
                ballots=[v for p,v in g["rounds"][0]["votes"].items() if p not in {target,g["imposter_id"]}]
                num.append(ballots.count(target))
                den.append(len(ballots))
            lo,hi=bounds(draws(np.array(num,float),np.array(den,float)))
            ids_table.append(dict(condition=cid,target=target,selected=sum(num),eligible=sum(den),
                                  rate=sum(num)/sum(den),low=lo,high=hi))
    csv_write(TABLES/"vote_target_ids.csv",ids_table)
    rounds=[]
    for rnd in (1,2,3):
        grouped=defaultdict(Counter)
        for g in games:
            c=grouped[g['scenario_id']]
            for m in g['round_metrics']:
                if m['round']==rnd:
                    c.update(reached=1,opps=m['vote_opportunities'],correct=m['correct_votes'],voted=int(m['vote_opportunities']>0))
            if g['rounds_played']==rnd: c[g['win_reason']]+=1
        v=list(grouped.values())
        a=np.array([c['correct'] for c in v],float)
        b=np.array([c['opps'] for c in v],float)
        lo,hi=bounds(draws(a,b))
        rounds.append(dict(round=rnd,**sum(v,Counter()),accuracy=a.sum()/b.sum(),low=lo,high=hi,chance=1/(5-rnd)))
    csv_write(TABLES/"rounds.csv",rounds)
    proj=ROOT/"runs/groq-private-v5-coverage48-r2/pilot_cost_projection.csv"
    projected=defaultdict(float)
    for r in csv.DictReader(proj.open()):projected[r['condition']]+=float(r['projected_cost_usd'])
    reserves=defaultdict(float)
    reservations={}
    for e in read_jsonl(RUN/"attempts.jsonl"):
        if e['event']=='start':reservations[e['attempt_id']]=e['reservation_usd']
        elif not e.get('response'):reserves[e['game_id'].split('/')[-1]]+=reservations[e['attempt_id']]
    costs=[]
    for r in conditions:
        k=r['id']
        costs.append(dict(condition=k,projected=projected[k],actual=r['cost'],difference=r['cost']-projected[k],
                          unknown_reserve=reserves[k],guard=r['cost']+reserves[k]))
    csv_write(TABLES/"costs.csv",costs)
    csv_write(TABLES/"scenario_games.csv",[dict(scenario=g['scenario_id'], condition=g['condition'], category=g['category'],
            word_id=g['word_id'], seat=g['initial_imposter_position'],**g['counts']) for g in games])


if __name__=="__main__":
    main()
