import asyncio
import copy
import csv
import json

import pytest

from imposter.analysis import analyze, estimate_from_pilot
from imposter.game import Game, Parsed, parse_response
from imposter.inference import Mock
from imposter.prompts import build_prompt
from imposter.runner import run_experiment
from imposter.storage import Store, accounting, read_jsonl


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Tests must never use network')
    monkeypatch.setattr('socket.socket.connect', forbidden)


class CorrectOnSecond(Mock):
    async def complete(self, messages, model, technique, action_id):
        result = await super().complete(messages, model, technique, action_id)
        if not action_id.endswith('/correction-1'):
            result['raw_response'] = 'REJECTED_PRIVATE_CANARY multiple alternatives'
        return result


def test_one_correction_all_conditions_and_no_feedback_leak(tmp_path, config):
    backend = CorrectOnSecond()
    result = asyncio.run(run_experiment(tmp_path, 'correct', config, games=1, backend=backend))
    assert result['completed'] == 12
    path = tmp_path / 'correct'
    actions = read_jsonl(path / 'actions.jsonl')
    validations = read_jsonl(path / 'validations.jsonl')
    assert len(backend.calls) == len(validations) == 2 * len(actions)
    assert len(backend.calls) == len(set(backend.calls))
    index = {v['validation_id']: v for v in validations}
    for action in actions:
        assert action['valid'] and not action['initial_valid']
        assert action['correction_attempted'] and action['correction_succeeded']
        first, second = [index[vid] for vid in action['validation_ids']]
        assert first['prompt'][1] == second['prompt'][1]
        assert second['prompt'][0]['content'].startswith(first['prompt'][0]['content'])
        assert 'STRICT OUTPUT CHECK' in second['prompt'][0]['content']
        assert first['technique'] == second['technique'] and first['model'] == second['model']
        assert 'REJECTED_PRIVATE_CANARY' not in json.dumps(second['prompt'])
        assert first['reason'] not in json.dumps(second['prompt'])
        assert len(second['prompt']) == 2 and [p['role'] for p in second['prompt']] == ['system', 'user']
    assert all('REJECTED_PRIVATE_CANARY' not in json.dumps(v['prompt']) for v in validations)
    for game in read_jsonl(path / 'games.jsonl'):
        assert 'REJECTED_PRIVATE_CANARY' not in json.dumps(game['rounds'])
        assert game['correction_successes'] == game['total_actions']
        assert game['validation_attempts'] <= 48
    resumed = Mock()
    assert asyncio.run(run_experiment(tmp_path, 'correct', resume=True, backend=resumed))['status'] == 'complete'
    assert not resumed.calls


@pytest.mark.parametrize('cut', ['after_initial', 'before_corrected_validation', 'before_action'])
def test_crash_boundaries_never_repeat_completed_inference(tmp_path, config, monkeypatch, cut):
    cfg = copy.deepcopy(config)
    cfg['game_workers'] = 1
    original_append = Store.append
    crashed = False

    def crash(self, file, record):
        nonlocal crashed
        matches = ((cut == 'after_initial' and file == 'validations.jsonl' and record['validation_attempt'] == 0) or
                   (cut == 'before_corrected_validation' and file == 'validations.jsonl' and record['validation_attempt'] == 1) or
                   (cut == 'before_action' and file == 'actions.jsonl'))
        if matches and not crashed:
            crashed = True
            if cut == 'after_initial':
                original_append(self, file, record)
            raise RuntimeError('simulated process interruption')
        original_append(self, file, record)

    monkeypatch.setattr(Store, 'append', crash)
    first = CorrectOnSecond()
    result = asyncio.run(run_experiment(tmp_path, 'resume', cfg, games=1, conditions=['C1'], backend=first))
    assert crashed and result['status'] == 'paused'
    assert len(first.calls) == (1 if cut == 'after_initial' else 2)
    monkeypatch.setattr(Store, 'append', original_append)
    second = CorrectOnSecond()
    result = asyncio.run(run_experiment(tmp_path, 'resume', resume=True, backend=second))
    assert result['status'] == 'complete'
    assert not set(first.calls) & set(second.calls)
    actions = read_jsonl(tmp_path / 'resume/actions.jsonl')
    assert len(first.calls) + len(second.calls) == 2 * len(actions)
    assert len(read_jsonl(tmp_path / 'resume/validations.jsonl')) == 2 * len(actions)


def test_both_attempts_in_costs_tokens_and_analysis(tmp_path, config):
    class Costed(CorrectOnSecond):
        async def complete(self, *args):
            result = await super().complete(*args)
            correction = args[-1].endswith('/correction-1')
            result.update(input_tokens=10, output_tokens=5, total_tokens=15,
                          actual_cost_usd=None if correction else .001,
                          estimated_cost_usd=.002 if correction else None)
            return result

    asyncio.run(run_experiment(tmp_path, 'costs', config, split='pilot', games=1, conditions=['C1'], backend=Costed()))
    path = tmp_path / 'costs'
    actions = read_jsonl(path / 'actions.jsonl')
    for a in actions:
        assert (a['input_tokens'], a['output_tokens'], a['total_tokens']) == (20, 10, 30)
        assert a['actual_cost_usd'] == .001 and a['estimated_cost_usd'] == .002
    ledger = accounting(read_jsonl(path / 'attempts.jsonl'))
    assert ledger['guard_spend_usd'] == pytest.approx(len(actions) * .003)
    assert ledger['requests'] == 2 * len(actions)
    analyze(path, samples=100)
    row = next(csv.DictReader((path / 'analysis/conditions.csv').open()))
    assert float(row['initial_invalid_rate']) == 1 and float(row['final_invalid_rate']) == 0
    assert int(row['correction_successes']) == len(actions)
    estimate_from_pilot(path, games=100)
    projection = list(csv.DictReader((path / 'pilot_cost_projection.csv').open()))
    assert sum(float(r['projected_cost_usd']) for r in projection) == pytest.approx(len(actions) * .003 * 100)
    assert sum(float(r['projected_validation_completions']) for r in projection) == len(actions) * 2 * 100


@pytest.mark.parametrize('word,leak', [('apple', 'APPLES'), ('tractor', "tractor's"),
                                     ('tractor', 'tractor-like'), ('tractor', 't-r-a-c-t-o-r'),
                                     ('butterfly', 'butterflies'), ('cactus', 'cacti'), ('scarf', 'scarves')])
def test_ordinary_disclosures_filtered_before_publication(word, leak):
    parsed = parse_response(json.dumps({'clue': leak}), 'ZS', 'CLUE', 'P1', ['P1', 'P2'], word)
    assert not parsed.valid and parsed.reason == 'target_disclosure'


def test_no_overbroad_substring_filter_and_private_json_reasoning(scenario, banks):
    assert parse_response('{"clue":"price"}', 'ZS', 'CLUE', 'P1', ['P1', 'P2'], 'rice').valid
    raw = '{"rationale":"PRIVATE_REASON_CANARY apple", "clue":"crisp"}'
    parsed = parse_response(raw, 'COT', 'CLUE', 'P1', ['P1', 'P2'], 'apple')
    assert parsed.valid and parsed.rationale == 'PRIVATE_REASON_CANARY apple'
    game = Game(scenario)
    game.add_clue(game.order[0], parsed)
    assert 'PRIVATE_REASON_CANARY' not in json.dumps(build_prompt(game.view(game.order[1]), 'CLUE', 'ZS', banks[1]))
    for technique in ('ZS', 'FS'):
        assert not parse_response(raw, technique, 'CLUE', 'P1', ['P1', 'P2'], 'apple').valid
    assert not parse_response('{"rationale":null,"clue":"crisp"}', 'COT', 'CLUE', 'P1', ['P1', 'P2'], 'apple').valid


def test_moderator_defense_rechecks_accepted_ordinary_clue(scenario):
    ordinary = next(p for p in scenario['orders'][0] if p != scenario['imposter_id'])
    scenario = {**scenario, 'orders': [[ordinary] + [p for p in order if p != ordinary] for order in scenario['orders']]}
    game = Game(scenario)
    with pytest.raises(ValueError, match='unsafe'):
        game.add_clue(ordinary, Parsed(scenario['word'], True))
    assert not game.clues and game.winner is None


def test_ordinary_disclosure_retry_never_exposes_word_to_imposter(tmp_path, config):
    class LeakyOrdinary(Mock):
        async def complete(self, messages, model, technique, action_id):
            result = await super().complete(messages, model, technique, action_id)
            ctx = json.loads(messages[1]['content'])
            if ctx['action'] == 'CLUE' and 'secret_word' in ctx and not action_id.endswith('/correction-1'):
                result['raw_response'] = json.dumps({'clue': ctx['secret_word']})
            return result

    asyncio.run(run_experiment(tmp_path, 'leaky', config, games=1, conditions=['C1'], backend=LeakyOrdinary()))
    path = tmp_path / 'leaky'
    game = read_jsonl(path / 'games.jsonl')[0]
    for a in read_jsonl(path / 'actions.jsonl'):
        if a['role'] == 'ordinary' and a['action'] == 'CLUE':
            assert a['initial_reason'] == 'target_disclosure' and a['correction_succeeded']
        if a['role'] == 'imposter':
            assert game['word'] not in json.dumps(a['prompt'])
    assert game['word'] not in json.dumps(game['rounds'])


def test_budget_guard_applies_before_correction(tmp_path, config):
    cfg = copy.deepcopy(config)
    cfg.update(budget_usd=.02, game_workers=1)
    for route in cfg['routes'].values():
        route.update(provider_slug='fixture', provider_name='Fixture', quantization='unknown',
                     verified_at='fixture', input_usd_per_million=1., output_usd_per_million=2.,
                     endpoint_metadata={'supported_parameters': ['response_format']})

    class ExpensiveInvalid(CorrectOnSecond):
        async def complete(self, *args):
            result = await super().complete(*args)
            result.update(actual_cost_usd=.019, provider='Fixture')
            return result

    backend = ExpensiveInvalid()
    status = asyncio.run(run_experiment(tmp_path, 'budget', cfg, split='pilot', games=1,
                                        conditions=['C1'], live=True, backend=backend))
    assert status['status'] == 'paused' and status['completed'] == 0
    assert len(backend.calls) == 1 and status['initial_invalid_actions'] == 1
    assert status['correction_attempts'] == 0 and status['final_invalid_actions'] == 0
    assert status['guard_spend_usd'] == pytest.approx(.019)
    assert len(read_jsonl(tmp_path / 'budget/validations.jsonl')) == 1
    assert not read_jsonl(tmp_path / 'budget/actions.jsonl')
