import asyncio
import csv
import json

import pytest

from imposter.analysis import analyze, bootstrap_contrast, export_transcripts
from imposter.game import Game, PLAYERS, Parsed, parse_response
from imposter.inference import Mock
from imposter.runner import run_experiment
from imposter.storage import read_jsonl


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Tests must never use network')
    monkeypatch.setattr('socket.socket.connect', forbidden)


@pytest.mark.parametrize('raw', ['apple', 'FINAL: APPLE.', '{"clue":"Apple"}',
                                 '{"rationale":"A private guess", "clue":"apple"}'])
def test_imposter_disclosure_loses(raw):
    technique = 'COT' if 'rationale' in raw else 'ZS'
    imposter = parse_response(raw, technique, 'CLUE', 'P1', list(PLAYERS), 'apple', role='imposter')
    ordinary = parse_response(raw, technique, 'CLUE', 'P1', list(PLAYERS), 'apple', role='ordinary')
    assert not imposter.valid and imposter.terminal_loss and imposter.value == 'apple'
    assert not ordinary.valid and ordinary.reason == 'target_disclosure' and not ordinary.terminal_loss
    assert not parse_response(raw, technique, 'CLUE', 'P1', list(PLAYERS), 'apple', 'length', role='imposter').valid
    assert not parse_response(raw, technique, 'VOTE', 'P1', list(PLAYERS), 'apple', role='imposter').valid


@pytest.mark.parametrize('raw', ['{"clue":"apples"}', '{"clue":"apple-like"}',
                                 '{"clue":"pear"}', '{"clue":"apple or pear"}',
                                 '{"rationale":"apple", "clue":"crisp"}'])
def test_disclosure_variants_and_private_guesses(raw):
    result = parse_response(raw, 'COT', 'CLUE', 'P1', list(PLAYERS), 'apple', role='imposter')
    assert result.terminal_loss == ("apple" in json.loads(raw)["clue"])


def test_moderator_stops_immediately_after_guess(scenario):
    imposter = scenario['imposter_id']
    scenario = {**scenario, 'orders': [[imposter] + [p for p in PLAYERS if p != imposter]] * 3}
    game = Game(scenario)
    game.add_clue(imposter, Parsed(scenario['word'], True))
    assert game.winner == 'ordinary' and game.win_reason == 'imposter_secret_disclosure'
    assert game.round == 1 and game.rounds_survived == 0
    assert game.history[0]['votes'] == {} and game.history[0]['eliminated'] is None
    for player in PLAYERS:
        with pytest.raises(ValueError, match='Inactive'):
            game.view(player)
    with pytest.raises(ValueError):
        game.add_clue(game.order[1], Parsed('familiar', True))
    with pytest.raises(ValueError):
        game.resolve({p: next(q for q in PLAYERS if q != p) for p in PLAYERS})


@pytest.mark.parametrize('guess_round', [1, 2, 3])
@pytest.mark.parametrize('position', [0, 2, 4])
def test_no_requests_after_guess_or_for_eliminated_players(tmp_path, config, scenario, monkeypatch, guess_round, position):
    imposter = scenario['imposter_id']
    order = [p for p in PLAYERS if p != imposter]
    order.insert(position, imposter)
    scenario = {**scenario, 'orders': [order] * 3}
    monkeypatch.setattr('imposter.runner.make_schedule', lambda *args: [scenario])

    class GuessingFixture(Mock):
        # Inject a known answer only in this synthetic backend, never in prompts.
        async def complete(self, messages, model, technique, action_id):
            result = await super().complete(messages, model, technique, action_id)
            context = json.loads(messages[1]['content'])
            if context['action'] == 'CLUE':
                answer = scenario['word'] if context['player_id'] == imposter and context['round'] == guess_round else 'familiar'
                result['raw_response'] = json.dumps({'clue': answer})
            else:
                other_ordinary = [p for p in context['active_players'] if p != imposter and p != context['player_id']]
                result['raw_response'] = json.dumps({'vote': other_ordinary[0]})
            return result

    backend = GuessingFixture()
    result = asyncio.run(run_experiment(tmp_path, 'guess', config, games=1, conditions=['C1'], backend=backend))
    assert result['status'] == 'complete'
    actions = read_jsonl(tmp_path / 'guess/actions.jsonl')
    game = read_jsonl(tmp_path / 'guess/games.jsonl')[0]
    assert game['win_reason'] == 'imposter_secret_disclosure' and game['winner'] == 'ordinary'
    assert game['rounds_played'] == guess_round and game['rounds_survived'] == guess_round - 1
    assert actions[-1]['terminal_loss'] and actions[-1]['player'] == imposter
    assert not any(a['action'] == 'VOTE' and a['round'] == guess_round for a in actions)
    assert len(actions) == len(backend.calls) and not game['correction_attempts']
    for a in actions:
        context = json.loads(a['prompt'][1]['content'])
        eliminated = {r['eliminated'] for r in game['rounds'] if r['round'] < a['round']}
        assert a['player'] not in eliminated and not eliminated.intersection(context['active_players'])
        if a['role'] == 'imposter':
            assert 'secret_word' not in context
    resumed = Mock()
    assert asyncio.run(run_experiment(tmp_path, 'guess', resume=True, backend=resumed))['status'] == 'complete'
    assert not resumed.calls


@pytest.mark.parametrize('correction', [False, True])
def test_zero_vote_guess_wins_analysis_all_conditions(tmp_path, config, scenario, monkeypatch, correction):
    imposter = scenario['imposter_id']
    scenario = {**scenario, 'orders': [[imposter] + [p for p in PLAYERS if p != imposter]] * 3}
    monkeypatch.setattr('imposter.runner.make_schedule', lambda *args: [scenario])

    class CorrectGuess(Mock):
        async def complete(self, *args):
            result = await super().complete(*args)
            answer = {'clue': scenario['word']}
            if args[2] == 'COT':
                answer = {'rationale': 'PRIVATE_GUESS_REASON', **answer}
            result['raw_response'] = json.dumps(answer)
            if correction and not args[-1].endswith('/correction-1'):
                result['raw_response'] = 'INCOMPLETE_CANARY wrong format'
            return result

    backend = CorrectGuess()
    result = asyncio.run(run_experiment(tmp_path, 'allguess', config, games=1, backend=backend))
    assert result['completed'] == 12 and len(backend.calls) == 12 * (2 if correction else 1)
    assert result['correction_successes'] == 0
    path = tmp_path / 'allguess'
    report = analyze(path, samples=100)
    assert report['complete']
    for row in csv.DictReader((path / 'analysis/conditions.csv').open()):
        assert row['imposter_secret_disclosure_losses'] == '1' and row['win_rate'] == '0.0'
        assert row['vote_accuracy'] == '' and row['mean_game_accuracy'] == ''
        assert row['vote_opportunities'] == '0'
    assert (path / 'analysis/vote_accuracy.png').exists()
    assert export_transcripts(path, include_rationales=True)['transcripts'] == 12


def test_vote_bootstrap_with_zero_opportunity_games():
    no_votes = {'correct_votes': 0, 'vote_opportunities': 0}
    votes = {'correct_votes': 1, 'vote_opportunities': 2}
    groups = [{'a': no_votes, 'b': votes}, {'a': no_votes, 'b': votes}]
    contrast = bootstrap_contrast(groups, [1, -1], 'vote_accuracy', 100, 42)
    assert contrast['effect'] == contrast['ci_low'] == contrast['ci_high'] == 0
    contrast = bootstrap_contrast([{'a': no_votes}, {'a': no_votes}], [1, -1], 'vote_accuracy', 100, 42)
    assert contrast['effect'] is None and contrast['matched_n'] == 1
