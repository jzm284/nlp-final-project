import json
from collections import Counter

import pytest

from imposter.game import Game, PLAYERS, Parsed, discloses_target, parse_response
from imposter.trials import make_schedule


@pytest.mark.parametrize('target,clue', [
    ('Buzz Lightyear', 'BUZZ LIGHTYEAR'), ('Monsters, Inc.', 'monsters inc'),
    ('Beyoncé', 'Beyonce'), ('E.T.', 'ET'), ('Wall-E', 'wall e'),
    ('Mission: Impossible', 'mission-impossible'), ('Mamma Mia!', 'Mamma Mia'),
    ('Apple', 'apple-like'), ('Up', 'up'), ('Snow White', 's-n-o-w-w-h-i-t-e'),
])
def test_disclosure_loss_precedes_one_word_validation(target, clue):
    parsed = parse_response(json.dumps({'clue': clue}), 'ZS', 'CLUE', 'P1',
                            list(PLAYERS), target, role='imposter')
    assert parsed.terminal_loss and not parsed.valid
    assert parsed.reason == 'target_disclosure'


@pytest.mark.parametrize('target,clue', [('Rice', 'price'), ('Snow White', 'snow'),
                                       ('The Lord of the Rings', 'rings')])
def test_partial_title_and_substrings_are_not_disclosures(target, clue):
    assert not discloses_target(clue, target)


def test_hint_is_private_and_multiword_fallback_is_legal(scenario):
    imposter = scenario['imposter_id']
    scenario = {**scenario, 'word': 'Keanu Reeves', 'hint': 'Nice guy',
                'orders': [[imposter] + [p for p in PLAYERS if p != imposter]] * 3}
    game = Game(scenario)
    for player in PLAYERS:
        context = game.view(player).context()
        assert ('hint' in context) == (player == imposter)
        assert ('secret_word' in context) == (player != imposter)
    parsed = parse_response('{"clue":"Nice guy"}', 'ZS', 'CLUE', imposter,
                            list(PLAYERS), scenario['word'], role='imposter', hint=scenario['hint'])
    assert parsed.valid and not parsed.terminal_loss
    game.add_clue(imposter, parsed)
    assert game.clues == [{'player': imposter, 'clue': 'nice guy'}]
    assert game.winner is None
    assert not parse_response('{"clue":"Nice guy"}', 'ZS', 'CLUE', 'P1',
                              list(PLAYERS), scenario['word']).valid


def test_category_first_sampling_not_flat_bank_sampling():
    # Deliberately unequal pool sizes distinguish the two sampling procedures.
    bank = [{'word_id': f'{c}-{i}', 'category': str(c), 'word': f'word{c}-{i}',
             'hint': f'hint{c}-{i}', 'split': 'evaluation'}
            for c in range(6) for i in range(1 if c == 0 else 10)]
    schedule = make_schedule(bank, 'evaluation', 6000, 42)
    counts = Counter(s['category'] for s in schedule)
    assert all(850 < count < 1150 for count in counts.values())
    pairs = Counter(s['word_id'] for s in schedule if s['category'] == '1')
    assert len(pairs) == 10 and all(60 < count < 140 for count in pairs.values())
    assert all((s['word'], s['hint']) in {(w['word'], w['hint']) for w in bank} for s in schedule)
    assert make_schedule(bank, 'evaluation', 10, 42) == schedule[:10]
    assert len({s['scenario_id'] for s in schedule}) == 6000


def test_pilot_category_subset_is_recorded_in_schedule_and_reproducible(banks):
    selected = ['Disney & Pixar', 'Famous People & Celebrities']
    schedule = make_schedule(banks[0], 'pilot', 10, 20261127, pilot_categories=selected)
    assert {s['category'] for s in schedule} == set(selected)
    assert all(s['split'] == 'pilot' for s in schedule)
    assert schedule == make_schedule(banks[0], 'pilot', 10, 20261127, pilot_categories=selected)
    for split, categories in [('evaluation', selected), ('pilot', []),
                              ('pilot', ['unknown']), ('pilot', selected * 2)]:
        with pytest.raises(ValueError, match='pilot_categories'):
            make_schedule(banks[0], split, 10, 42, pilot_categories=categories)


@pytest.mark.parametrize('role,action', [('imposter', 'CLUE'), ('ordinary', 'VOTE')])
def test_few_shot_responses_match_live_contract(banks, scenario, role, action):
    from imposter.prompts import build_prompt, validate_demos
    game = Game(scenario)
    player = next(p for p in PLAYERS if game.role(p) == role)
    system = build_prompt(game.view(player), action, 'FS', banks[1])[0]['content']
    lines = system.splitlines()
    responses = [json.loads(line.removeprefix('RESPONSE: ')) for line in lines if line.startswith('RESPONSE: ')]
    contexts = [json.loads(line.removeprefix('GAME DATA: ')) for line in lines if line.startswith('GAME DATA: ')]
    assert len(responses) == len(contexts) == 3
    assert '"answer"' not in system and 'FINAL:' not in system
    for context, response in zip(contexts, responses):
        assert set(response) == {action.lower()} | ({'inferred_secret'} if role == 'imposter' else set())
        assert context['action'] == action
        parsed = parse_response(json.dumps(response), 'FS', action, context['player_id'],
                                context['active_players'], context.get('secret_word', ''),
                                role=role, hint=context.get('hint'))
        assert parsed.valid and not parsed.format_recovered
        if action == 'VOTE':
            assert response['vote'] in context['legal_vote_targets']
    import copy
    bad = copy.deepcopy(banks[1])
    bad[f'{role}_{action}'][0]['answer'] = {'answer': responses[0]}
    with pytest.raises(ValueError, match='exact live JSON'):
        validate_demos(bad)


@pytest.mark.parametrize('technique', ['ZS', 'FS', 'COT'])
def test_private_guess_can_name_secret_without_disclosure_or_leak(scenario, banks, technique):
    from imposter.prompts import build_prompt
    imposter = scenario['imposter_id']
    scenario = {**scenario, 'word': 'PRIVATE_TARGET_CANARY',
                'orders': [[imposter] + [p for p in PLAYERS if p != imposter]] * 3}
    game = Game(scenario)
    response = {'inferred_secret': scenario['word'], 'clue': 'familiar'}
    if technique == 'COT':
        response = {'rationale': 'PRIVATE_EXPLANATION_CANARY', **response}
    parsed = parse_response(json.dumps(response), technique, 'CLUE', imposter,
                            list(PLAYERS), scenario['word'], role='imposter', hint=scenario['hint'])
    assert parsed.valid and not parsed.terminal_loss and not parsed.format_recovered
    assert parsed.inferred_secret == scenario['word']
    game.add_clue(imposter, parsed)
    assert game.winner is None
    assert game.clues == [{'player': imposter, 'clue': 'familiar'}]
    for player in PLAYERS:
        context = game.view(player).context()
        assert 'inferred_secret' not in context
        assert 'PRIVATE_TARGET_CANARY' not in json.dumps(context['public_history'])
        assert 'PRIVATE_EXPLANATION_CANARY' not in json.dumps(build_prompt(game.view(player), 'CLUE', 'ZS', banks[1]))
    response['clue'] = scenario['word']
    loss = parse_response(json.dumps(response), technique, 'CLUE', imposter, list(PLAYERS),
                          scenario['word'], role='imposter', hint=scenario['hint'])
    assert loss.terminal_loss and not loss.valid


@pytest.mark.parametrize('role,action,guess', [('ordinary', 'CLUE', 'apple'),
                                             ('imposter', 'VOTE', 'apple'),
                                             ('imposter', 'CLUE', {'bad': 'type'})])
def test_private_guess_field_is_restricted(role, action, guess):
    response = {'inferred_secret': guess, action.lower(): 'green' if action == 'CLUE' else 'P2'}
    parsed = parse_response(json.dumps(response), 'ZS', action, 'P1', list(PLAYERS), 'apple', role=role)
    assert not parsed.valid and parsed.reason == 'malformed_response'


def test_private_guess_survives_logging_and_resume_without_becoming_public(tmp_path, config, scenario, monkeypatch):
    import asyncio
    from imposter.inference import Mock
    from imposter.runner import run_experiment
    from imposter.storage import read_jsonl
    monkeypatch.setattr('imposter.runner.make_schedule', lambda *args: [scenario])

    class KnowsSecret(Mock):
        async def complete(self, messages, model, technique, action_id):
            result = await super().complete(messages, model, technique, action_id)
            context = json.loads(messages[1]['content'])
            response = json.loads(result['raw_response'])
            if context['action'] == 'CLUE' and 'hint' in context:
                response.update(inferred_secret=scenario['word'], clue='familiar')
            result['raw_response'] = json.dumps(response)
            return result

    result = asyncio.run(run_experiment(tmp_path, 'private', config, games=1, backend=KnowsSecret()))
    assert result['status'] == 'complete' and result['completed'] == 12
    actions = read_jsonl(tmp_path / 'private/actions.jsonl')
    for action in actions:
        context = json.loads(action['prompt'][1]['content'])
        assert 'inferred_secret' not in json.dumps(context['public_history'])
        if action['action'] == 'CLUE' and action['role'] == 'imposter':
            assert action['inferred_secret'] == scenario['word']
            assert action['valid'] and not action['terminal_loss'] and not action['correction_attempted']
    assert all(g['win_reason'] != 'imposter_secret_disclosure' for g in read_jsonl(tmp_path / 'private/games.jsonl'))
    resumed = Mock()
    assert asyncio.run(run_experiment(tmp_path, 'private', resume=True, backend=resumed))['status'] == 'complete'
    assert not resumed.calls


def test_few_shot_prompt_is_stable_after_frozen_json_roundtrip(scenario, banks):
    from imposter.prompts import build_prompt
    frozen = json.loads(json.dumps(banks[1], sort_keys=True))
    game = Game(scenario)
    for role, action in [('imposter', 'CLUE'), ('ordinary', 'VOTE')]:
        player = next(p for p in PLAYERS if game.role(p) == role)
        for correction in [False, True]:
            assert build_prompt(game.view(player), action, 'FS', banks[1], correction=correction) == build_prompt(
                game.view(player), action, 'FS', frozen, correction=correction)


def test_few_shot_resume_after_persisted_validation(tmp_path, config, scenario, monkeypatch):
    import asyncio
    from imposter.inference import Mock
    from imposter.runner import run_experiment
    from imposter.storage import Store
    monkeypatch.setattr('imposter.runner.make_schedule', lambda *args: [scenario])
    original = Store.append
    stopped = False

    def stop_after_few_shot(self, file, record):
        nonlocal stopped
        original(self, file, record)
        if file == 'validations.jsonl' and record['technique'] == 'FS' and not stopped:
            stopped = True
            raise RuntimeError('simulated crash after few-shot validation')

    monkeypatch.setattr(Store, 'append', stop_after_few_shot)
    first = Mock()
    result = asyncio.run(run_experiment(tmp_path, 'fs-resume', config, games=1, conditions=['C5'], backend=first))
    assert result['status'] == 'paused' and stopped
    monkeypatch.setattr(Store, 'append', original)
    second = Mock()
    result = asyncio.run(run_experiment(tmp_path, 'fs-resume', resume=True, backend=second))
    assert result['status'] == 'complete'
    assert not set(first.calls) & set(second.calls)
