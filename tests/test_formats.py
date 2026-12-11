"""Regression cases from Groq responses plus adversarial ambiguity/legality cases."""
import asyncio
import csv
import json
from dataclasses import replace

import pytest

from imposter.cli import main
from imposter.format_audit import audit_formats
from imposter.game import Game, PLAYERS, parse_response
from imposter.inference import Mock
from imposter.prompts import build_prompt
from imposter.runner import run_experiment
from imposter.storage import read_jsonl


@pytest.mark.parametrize('raw,action,value', [
    ('Rural.', 'CLUE', 'rural'),
    ('Tusks', 'CLUE', 'tusks'),
    ('FINAL: tusk.', 'CLUE', 'tusk'),
    ('"TRAILER"', 'CLUE', 'trailer'),
    ('"CLUE: Engine"', 'CLUE', 'engine'),
    ('CLUE: Mammal', 'CLUE', 'mammal'),
    ('{"action": "CLUE", "clue": "engine", "player_id": "P1"}', 'CLUE', 'engine'),
    ('P2', 'VOTE', 'P2'),
    ('P2.', 'VOTE', 'P2'),
    ('FINAL: P3.', 'VOTE', 'P3'),
    ('VOTE: P2', 'VOTE', 'P2'),
    (' final :p2 ', 'VOTE', 'P2'),
    ('**FINAL: P2**', 'VOTE', 'P2'),
    ('FINAL: “P2”.', 'VOTE', 'P2'),
    ('```text\nFINAL: P2\n```', 'VOTE', 'P2'),
    ('```json\n{"vote":"P2"}\n```', 'VOTE', 'P2'),
    ('{"final":"P2", "action":"VOTE", "player_id":"P1"}', 'VOTE', 'P2'),
    ('FINAL: `mother-in-law`', 'CLUE', 'mother-in-law'),
])
@pytest.mark.parametrize('technique', ['ZS', 'FS', 'COT'])
def test_unambiguous_format_recovery(raw, action, value, technique):
    result = parse_response(raw, technique, action, 'P1', list(PLAYERS), 'apple')
    assert result.valid and result.value == value and result.format_recovered


@pytest.mark.parametrize('raw', [
    'P2 or P3', 'FINAL: P2 / P3', 'FINAL: P2\nFINAL: P3',
    'FINAL: P2\nVOTE: P3', 'VOTE: P2\nFINAL: P3',
    'FINAL: P2\nActually P3', 'I vote for P2', 'FINAL: P2 because suspicious',
    'FINAL: P2..', 'FINAL: P2...', '"P2', 'FINAL: <P2>',
    '{"vote":"P2","vote":"P3"}', '{"vote":"P2","final":"P3"}',
    '{"vote":["P2","P3"]}', '{"vote":2}', '{"vote":null}',
    '{"vote":"P2","explanation":"P3"}', '{"clue":"P2"}',
    '{"vote":"P2","player_id":"P3"}', '{"vote":"P2","action":"CLUE"}',
    '["P2"]', '```\nP2\n```\nP3', '', '   ', 'FINAL:', 'CLUE: P2',
])
def test_ambiguity_and_prose_never_salvaged(raw):
    for technique in ('ZS', 'FS', 'COT'):
        result = parse_response(raw, technique, 'VOTE', 'P1', ['P1', 'P2', 'P3'], 'apple')
        assert not result.valid and result.value is None and not result.format_recovered


@pytest.mark.parametrize('value,reason', [('P1', 'illegal_vote'), ('P5', 'illegal_vote'),
                                        ('P99', 'invalid_vote_format'), ('P2 or P3', 'invalid_vote_format')])
@pytest.mark.parametrize('envelope', ['{}', 'FINAL: {}.', '"{}"', '{{"vote":"{}"}}'])
def test_normalization_never_makes_an_illegal_vote_legal(value, reason, envelope):
    result = parse_response(envelope.format(value), 'ZS', 'VOTE', 'P1', ['P1', 'P2', 'P3'], 'apple')
    assert not result.valid and result.reason == reason


@pytest.mark.parametrize('raw', ['APPLE', 'FINAL: apple.', '"Apple".', 'CLUE: `apple`',
                                 '{"clue":"apple"}', '```\nFINAL: apple\n```'])
def test_disclosure_checked_after_normalization(raw):
    result = parse_response(raw, 'ZS', 'CLUE', 'P1', list(PLAYERS), 'apple')
    assert not result.valid and result.reason == 'target_disclosure'


@pytest.mark.parametrize('raw', ['two words', '"tractor\'s engine"', 'FINAL: café',
                                 'FINAL: P2.', 'FINAL: green..', '[pass]'])
def test_clue_content_is_never_rewritten(raw):
    assert not parse_response(raw, 'ZS', 'CLUE', 'P1', list(PLAYERS), 'apple').valid


def test_rationale_and_truncation_are_not_silently_salvaged():
    raw = 'PRIVATE_CANARY\nFINAL: P2.'
    result = parse_response(raw, 'COT', 'VOTE', 'P1', list(PLAYERS), 'apple')
    assert result.valid and result.rationale == 'PRIVATE_CANARY' and result.format_recovered
    for technique in ('ZS', 'FS'):
        assert not parse_response(raw, technique, 'VOTE', 'P1', list(PLAYERS), 'apple').valid
    for raw in ('FINAL: P2', 'P2', '{"vote":"P2"}', raw):
        assert parse_response(raw, 'COT', 'VOTE', 'P1', list(PLAYERS), 'apple', 'length').reason == 'truncation'
    for value, action in [('green', 'CLUE'), ('p2', 'VOTE')]:
        result = parse_response('FINAL: ' + value, 'ZS', action, 'P1', list(PLAYERS), 'apple')
        assert result.valid and not result.format_recovered and result.parse_format == 'final'


def test_prompt_contract_uses_only_permitted_information(scenario, banks):
    game = Game({**scenario, 'word': 'PRIVATE_TARGET'})
    for player in PLAYERS:
        view = replace(game.view(player), active_players=('P1', 'P2', 'P3'))
        if player not in view.active_players:
            continue
        for action in ('CLUE', 'VOTE'):
            prompt = build_prompt(view, action, 'ZS', banks[1])
            context = json.loads(prompt[1]['content'])
            assert ('PRIVATE_TARGET' in json.dumps(prompt)) == (view.role == 'ordinary')
            assert prompt[0]['content'].endswith('}')  # exact JSON contract, no terminal period
            assert set(json.loads(prompt[0]['content'].splitlines()[-1])) == {action.lower()} | ({'inferred_secret'} if view.role == 'imposter' and action == 'CLUE' else set())
            if action == 'VOTE':
                assert context['legal_vote_targets'] == [p for p in view.active_players if p != player]
                assert context['legal_vote_targets'] == sorted(set(context['legal_vote_targets']))
                assert 'secret_word' not in prompt[0]['content']
            else:
                assert 'legal_vote_targets' not in context
    imposter = game.view(scenario['imposter_id'])
    fs = build_prompt(imposter, 'CLUE', 'FS', banks[1])[0]['content']
    assert fs.index('Fictional demonstrations') < fs.index('CURRENT TASK')


def test_recovered_actions_no_extra_calls_no_private_leak_and_resume(tmp_path, config):
    class Wrapped(Mock):
        async def complete(self, *args):
            result = await super().complete(*args)
            payload = json.loads(result['raw_response'])
            result['raw_response'] = 'FINAL: ' + payload.get('clue', payload.get('vote')) + '.'
            if args[2] == 'COT':
                result['raw_response'] = 'PRIVATE_CANARY\n' + result['raw_response']
            return result
    backend = Wrapped()
    result = asyncio.run(run_experiment(tmp_path, 'wrapped', config, games=1, backend=backend))
    assert result['status'] == 'complete' and result['completed'] == 12
    actions = read_jsonl(tmp_path / 'wrapped/actions.jsonl')
    assert len(actions) == len(backend.calls) == len(set(backend.calls))
    assert all(a['valid'] and a['format_recovered'] for a in actions)
    assert all('PRIVATE_CANARY' not in json.dumps(a['prompt']) for a in actions)
    for a in actions:
        if a['action'] == 'VOTE':
            assert a['value'] in json.loads(a['prompt'][1]['content'])['legal_vote_targets']
    resumed = Mock()
    assert asyncio.run(run_experiment(tmp_path, 'wrapped', resume=True, backend=resumed))['status'] == 'complete'
    assert resumed.calls == []


def test_offline_audit_does_not_change_original_data(tmp_path, config, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError('No network allowed')
    monkeypatch.setattr('socket.socket.connect', no_network)
    asyncio.run(run_experiment(tmp_path, 'original', config, games=1, conditions=['C1']))
    path = tmp_path / 'original'
    # Simulate one historical strict-parser rejection, preserving its prompt context.
    actions = read_jsonl(path / 'actions.jsonl')
    actions[0].update(raw_response='Rural.', value=None, valid=False, reason='malformed_response')
    (path / 'actions.jsonl').write_text(''.join(json.dumps(a) + '\n' for a in actions))
    original = {p.name: p.read_bytes() for p in path.iterdir() if p.is_file()}
    assert main(['audit-formats', '--runs-dir', str(tmp_path), '--run-id', 'original',
                 '--output', str(tmp_path / 'audit')]) == 0
    summary = json.loads((tmp_path / 'audit/summary.json').read_text())
    assert summary['recovered_invalid'] == 1 and summary['current_invalid'] == 0
    assert summary['previously_valid_changed'] == 0
    assert len(list(csv.DictReader((tmp_path / 'audit/actions.csv').open()))) == len(actions)
    assert original == {p.name: p.read_bytes() for p in path.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match='outside'):
        audit_formats(path, path / 'audit')
