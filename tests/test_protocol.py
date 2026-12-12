import json
from collections import Counter
from dataclasses import replace

import pytest

from imposter.conditions import CONDITIONS
from imposter.game import Game, PLAYERS, Parsed, parse_response, random_baseline
from imposter.prompts import build_prompt
from imposter.trials import load_banks, make_schedule, speaking_position_counts


def clues(game):
    for p in game.order:
        game.add_clue(p, Parsed('distinctive', True))


def votes_for(game, target):
    return {p: target if p != target else next(q for q in game.active if q != p) for p in game.active}


def test_exact_conditions():
    assert [(c.imposter_model, c.ordinary_model, c.imposter_technique, c.detector_technique) for c in CONDITIONS.values()] == [
        ('8B','8B','ZS','ZS'), ('70B','70B','ZS','ZS'), ('8B','70B','ZS','ZS'), ('70B','8B','ZS','ZS'),
        ('8B','8B','FS','ZS'), ('8B','8B','COT','ZS'), ('8B','8B','ZS','FS'), ('8B','8B','ZS','COT'),
        ('70B','70B','FS','ZS'), ('70B','70B','COT','ZS'), ('70B','70B','ZS','FS'), ('70B','70B','ZS','COT'),
        ('OSS120B','70B','ZS','ZS'), ('70B','OSS120B','ZS','ZS'), ('OSS120B','OSS120B','ZS','ZS')]
    for c in CONDITIONS.values():
        assert c.assignment('ordinary','CLUE')[1] == 'ZS'
        assert c.assignment('imposter','VOTE')[1] == 'ZS'


@pytest.mark.parametrize('seed', [0, 1, 42, 123, 20261127, 999999])
def test_schedule_balance_reproducibility(banks, seed):
    a = make_schedule(banks[0], 'evaluation', 100, seed)
    assert a == make_schedule(banks[0], 'evaluation', 100, seed)
    assert Counter(s['imposter_id'] for s in a) == dict.fromkeys(PLAYERS, 20)
    assert Counter(s['initial_imposter_position'] for s in a) == dict.fromkeys(range(1,6),20)
    assert set(Counter((s['imposter_id'],s['initial_imposter_position']) for s in a).values()) == {4}
    assert all(s['hint'] for s in a)
    assert len({s['category'] for s in a}) == 6
    for round_number in (1, 2, 3):
        assert speaking_position_counts(a, round_number) == {
            p: dict.fromkeys(map(str, range(1, 6)), 20) for p in PLAYERS}
    # Each player is imposter in each first-round seat four times, ordinary 16 times.
    for p in PLAYERS:
        for position in range(5):
            for role, count in [('imposter', 4), ('ordinary', 16)]:
                assert sum(s['orders'][0][position] == p and
                           (s['imposter_id'] == p) == (role == 'imposter') for s in a) == count
    # Short pilot/debug runs are prefixes of the same bank schedule, not rebalanced replacements.
    for n in (1, 2, 5, 20, 25, 99):
        assert make_schedule(banks[0], 'evaluation', n, seed) == a[:n]
    for start in range(0, 100, 5):
        block = a[start:start + 5]
        assert speaking_position_counts(block) == {p: dict.fromkeys(map(str, range(1, 6)), 1) for p in PLAYERS}
        assert Counter(s['imposter_id'] for s in block) == dict.fromkeys(PLAYERS, 1)
        assert Counter(s['initial_imposter_position'] for s in block) == dict.fromkeys(range(1, 6), 1)
    for s in a:
        assert all(set(o) == set(PLAYERS) for o in s['orders'])
        assert len(set(s['tie_seeds'])) == 3


def test_word_demo_split_separation(banks):
    words, demos = banks
    pilot = {w['word'] for w in words if w['split']=='pilot'}
    evaluation = {w['word'] for w in words if w['split']=='evaluation'}
    assert not pilot & evaluation
    assert not (pilot|evaluation) & set(demos['reserved_words'])
    assert len(evaluation) == 150 and len(pilot) == 30
    evaluation_counts = Counter(w['category'] for w in words if w['split'] == 'evaluation')
    pilot_counts = Counter(w['category'] for w in words if w['split'] == 'pilot')
    assert len(evaluation_counts) == 6 and set(evaluation_counts.values()) == {25}
    assert pilot_counts == dict.fromkeys(evaluation_counts, 5)


@pytest.mark.parametrize('mutation,match', [('reserved', 'overlap'), ('category', 'category'), ('coverage', '6 categories')])
def test_word_bank_rejects_contamination_and_category_regressions(tmp_path, banks, config, mutation, match):
    import csv
    words = [dict(w) for w in banks[0]]
    if mutation == 'reserved':
        words[0]['word'] = 'rainfall'
    elif mutation == 'category':
        words[0]['category'] = 'Category including ' + words[0]['word']
        # Keep the category sizes unchanged so the direct disclosure check is exercised.
        for word in words[1:5]:
            word['category'] = words[0]['category']
    else:
        for word in words:
            if word['category'] == 'Animals':
                word['category'] = words[0]['category']
    path = tmp_path / 'words.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(words[0]))
        writer.writeheader()
        writer.writerows(words)
    with pytest.raises(ValueError, match=match):
        load_banks(path, config['demonstrations'])


def test_information_boundary_and_sequential_clues(scenario, banks):
    scenario = {**scenario, 'word':'ULTRAPRIVATECANARY'}
    game = Game(scenario)
    assert Counter(game.role(p) for p in PLAYERS) == {'ordinary':4,'imposter':1}
    for i,p in enumerate(game.order):
        view = game.view(p)
        history = view.context()['public_history']
        assert len(history[-1]['clues']) == i
        assert 'votes' not in history[-1]
        messages = build_prompt(view,'CLUE','ZS',banks[1])
        text = json.dumps(messages)
        assert ('ULTRAPRIVATECANARY' in text) == (game.role(p)=='ordinary')
        assert 'condition' not in view.context() and 'model' not in view.context()
        assert 'imposter_id' not in text and 'rationale' not in text
        game.add_clue(p, Parsed(f'clue',True))
    with pytest.raises(ValueError):
        build_prompt(replace(game.view(scenario['imposter_id']),secret_word='LEAK'),'CLUE','ZS',banks[1])


def test_views_immutable_and_votes_frozen(scenario, banks):
    game=Game(scenario); clues(game)
    views={p: game.view(p) for p in PLAYERS}
    snapshots={p: build_prompt(v,'VOTE','ZS',banks[1]) for p,v in views.items()}
    victim=next(p for p in PLAYERS if game.role(p)=='ordinary')
    game.resolve(votes_for(game,victim))
    for p,v in views.items():
        assert build_prompt(v,'VOTE','ZS',banks[1]) == snapshots[p]
        assert 'votes' not in v.context()['public_history'][-1]
    view = game.view(game.active[0]).context()
    assert view['public_history'][0]['eliminated']==victim
    assert 'role' not in view['public_history'][0]
    assert victim not in view['active_players'] and victim not in view['speaking_order']
    with pytest.raises(ValueError): game.view(victim)
    with pytest.raises(ValueError): game.add_clue(victim,Parsed('wrong',True))


def test_parity_and_max_actions(scenario):
    game=Game(scenario); actions=0
    for round_number in range(1,4):
        assert len(game.active)==6-round_number
        actions += len(game.active)*2
        clues(game)
        victim=next(p for p in game.active if game.role(p)=='ordinary')
        game.resolve(votes_for(game,victim))
    assert game.winner=='imposter' and game.rounds_survived==3 and actions==24
    with pytest.raises(ValueError): game.view(game.active[0])


def test_immediate_elimination(scenario):
    game=Game(scenario); clues(game)
    game.resolve(votes_for(game,scenario['imposter_id']))
    assert game.winner=='ordinary' and game.round==1 and game.rounds_survived==0


def test_plurality_tie_all_abstain_and_legal_votes(scenario):
    game=Game(scenario); clues(game)
    with pytest.raises(ValueError): game.resolve(dict.fromkeys(PLAYERS,'P1'))
    with pytest.raises(ValueError): game.resolve(dict.fromkeys(PLAYERS,'P6'))
    votes={'P1':'P2','P2':'P1','P3':'P2','P4':'P3','P5':'P4'}
    assert game.resolve(votes)['eliminated']=='P2'  # two votes, no majority
    winners=set()
    for seed in range(100):
        g=Game({**scenario,'tie_seeds':[seed,0,0]}); clues(g)
        rec=g.resolve(dict.fromkeys(PLAYERS,None))
        assert rec['tie']; winners.add(rec['eliminated'])
    assert winners==set(PLAYERS)
    tie_votes={'P1':'P2','P2':'P1','P3':'P2','P4':'P1','P5':'P3'}
    winners=set()
    for seed in range(30):
        g=Game({**scenario,'tie_seeds':[seed,0,0]}); clues(g)
        winners.add(g.resolve(tie_votes)['eliminated'])
    assert winners=={'P1','P2'}


@pytest.mark.parametrize('raw,tech,action,reason',[
    ('some prose FINAL: green','ZS','CLUE','invalid_clue_format'),
    ('FINAL: green\nFINAL: blue','COT','CLUE','malformed_response'),
    ('FINAL: green\nextra','COT','CLUE','malformed_response'),
    ('reason\nFINAL: green','ZS','CLUE','malformed_response'),
    ('FINAL: APPLE','ZS','CLUE','target_disclosure'),
    ('FINAL: two words','ZS','CLUE','invalid_clue_format'),
    ('FINAL: P1','ZS','CLUE','invalid_clue_format'),
    ('FINAL: café','ZS','CLUE','invalid_clue_format'),
    ('FINAL: P1','ZS','VOTE','illegal_vote'),
    ('FINAL: P5','ZS','VOTE','illegal_vote'),
    ('FINAL: P2 or P3','ZS','VOTE','invalid_vote_format'),
])
def test_invalid_parser(raw,tech,action,reason):
    p=parse_response(raw,tech,action,'P1',['P1','P2','P3'],'apple')
    assert not p.valid and p.reason==reason and p.value is None


def test_valid_parser_and_private_rationale(scenario, banks):
    p=parse_response('private canary\nFINAL: green','COT','CLUE','P1',list(PLAYERS),'apple')
    assert p.valid and p.rationale=='private canary'
    game=Game(scenario); game.add_clue(game.order[0],p)
    assert 'canary' not in json.dumps(build_prompt(game.view(game.order[1]),'CLUE','ZS',banks[1]))
    p=parse_response('FINAL: apple','ZS','CLUE','P1',list(PLAYERS),'apple')
    game.add_clue(game.order[1],p)
    text=game.view(scenario['imposter_id']).public_history_json
    assert '[pass]' in text and 'apple' not in text and 'target_disclosure' not in text
    assert parse_response(' \nFINAL: p2 \n','ZS','VOTE','P1',list(PLAYERS),'apple').value=='P2'
    assert parse_response("FINAL: mother-in-law",'FS','CLUE','P1',list(PLAYERS),'apple').valid
    assert parse_response('FINAL: green','ZS','CLUE','P1',list(PLAYERS),'apple','length').reason=='truncation'


def test_prompt_variants_same_context_and_fixed_actions(scenario,banks):
    game=Game(scenario)
    for role,action in [('imposter','CLUE'),('ordinary','VOTE')]:
        player=next(p for p in PLAYERS if game.role(p)==role)
        messages=[build_prompt(game.view(player),action,t,banks[1]) for t in ('ZS','FS','COT')]
        assert messages[0][1] == messages[1][1] == messages[2][1]
        assert 'demonstrations' in messages[1][0]['content']
        assert 'demonstrations' not in messages[2][0]['content']
    ordinary=next(p for p in PLAYERS if game.role(p)=='ordinary')
    with pytest.raises(ValueError): build_prompt(game.view(ordinary),'CLUE','FS',banks[1])


def test_random_baseline():
    r=random_baseline(30000,42)
    assert abs(r['imposter_win_rate']-.4)<.015
    for actual, expected in zip(r['ordinary_vote_accuracy_by_round'],[.25,1/3,.5]):
        assert abs(actual-expected)<.015
