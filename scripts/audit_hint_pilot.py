"""Audit frozen hint-protocol runs without inference or changing their records."""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from imposter.game import Game, Parsed, parse_response, discloses_target
from imposter.prompts import build_prompt
from imposter.runner import code_hash
from imposter.storage import accounting, read_jsonl
from imposter.trials import digest


def audit(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    demos = json.loads((path / 'demonstrations.json').read_text())
    scenarios = {s['scenario_id']: s for s in read_jsonl(path / 'schedule.jsonl')}
    games = read_jsonl(path / 'games.jsonl')
    actions = read_jsonl(path / 'actions.jsonl')
    validations = read_jsonl(path / 'validations.jsonl')
    by_game = defaultdict(list)
    for action in actions:
        by_game[action['game_id']].append(action)
    failures = []
    def check(ok, label, identity):
        if not ok:
            failures.append({'check': label, 'id': identity})
    check(manifest['code_hash'] == code_hash(), 'auditor_uses_frozen_source', manifest['run_id'])
    for game in games:
        state = Game(scenarios[game['scenario_id']])
        votes = {}
        for action in by_game[game['game_id']]:
            aid = action['action_id']
            check(not state.winner, 'no_actions_after_termination', aid)
            if state.winner:
                continue
            view = state.view(action['player'])
            expected = build_prompt(view, action['action'], action['technique'], demos)
            check(expected == action['prompt'], 'exact_permitted_player_context', aid)
            check(digest(expected) == action['prompt_hash'], 'prompt_hash', aid)
            check(action['role'] == state.role(action['player']), 'role', aid)
            parsed = Parsed(**{k: action[k] for k in Parsed.__dataclass_fields__})
            if action['action'] == 'CLUE':
                check(not votes, 'clues_before_votes', aid)
                state.add_clue(action['player'], parsed)
                if parsed.terminal_loss:
                    check(not action['correction_attempted'] or action['initial_reason'] != 'target_disclosure',
                          'no_retry_of_terminal_disclosure', aid)
            else:
                check(len(state.clues) == len(state.active), 'complete_clue_round_before_vote', aid)
                votes[action['player']] = action['value'] if action['valid'] else None
                if len(votes) == len(state.active):
                    state.resolve(votes)
                    votes = {}
        check(state.winner == game['winner'] and state.win_reason == game['win_reason'], 'outcome_replay', game['game_id'])
        check(state.history == game['rounds'], 'full_transcript_replay', game['game_id'])
    for v in validations:
        context = json.loads(v['prompt'][1]['content'])
        scenario = scenarios[v['scenario_id']]
        parsed = parse_response(v['raw_response'], v['technique'], v['action'], v['player'],
                                context['active_players'], scenario['word'], v['finish_reason'],
                                role=v['role'], hint=context.get('hint'))
        check(all(v[k] == value for k, value in asdict(parsed).items()), 'parse_replay', v['validation_id'])
    for scenario in scenarios.values():
        matched = [g for g in games if g['scenario_id'] == scenario['scenario_id']]
        check(len(matched) == len(manifest['conditions']), 'matched_conditions_complete', scenario['scenario_id'])
    imposter_clues = [a for a in actions if a['role'] == 'imposter' and a['action'] == 'CLUE']
    hint_copies = [a for a in imposter_clues if a['value'] and
                   a['value'].casefold() == scenarios[a['scenario_id']]['hint'].casefold()]
    first_seat = [a for a in imposter_clues if a['round'] == 1 and
                  scenarios[a['scenario_id']]['initial_imposter_position'] == 1]
    by_condition = {}
    for condition in manifest['conditions']:
        cid = condition['id']
        gs = [g for g in games if g['condition'] == cid]
        aa = [a for a in actions if a['condition'] == cid]
        by_condition[cid] = {'games': len(gs), 'imposter_wins': sum(g['winner'] == 'imposter' for g in gs),
                             'outcomes': dict(Counter(g['win_reason'] for g in gs)),
                             'actions': len(aa), 'initial_invalid': sum(not a['initial_valid'] for a in aa),
                             'final_invalid': sum(not a['valid'] for a in aa)}
    return {'run_id': manifest['run_id'], 'mode': manifest['mode'], 'split': manifest['split'],
            'games': len(games), 'scenarios': len(scenarios),
            'unique_targets': len({s['word_id'] for s in scenarios.values()}),
            'category_games': dict(Counter(g['category'] for g in games)),
            'target_scenarios': dict(Counter(s['word'] for s in scenarios.values())),
            'audit_failures': failures, 'outcomes': dict(Counter(g['win_reason'] for g in games)),
            'zero_vote_games': sum(g['vote_opportunities'] == 0 for g in games),
            'disclosure_rounds': dict(Counter(g['rounds_played'] for g in games if g['win_reason'] == 'imposter_secret_disclosure')),
            'actions': len(actions), 'validations': len(validations),
            'initial_invalid': sum(not a['initial_valid'] for a in actions),
            'corrections': sum(a['correction_attempted'] for a in actions),
            'correction_successes': sum(a['correction_succeeded'] for a in actions),
            'final_invalid': sum(not a['valid'] for a in actions),
            'initial_invalid_reasons': dict(Counter(a['initial_reason'] for a in actions if not a['initial_valid'])),
            'final_invalid_reasons': dict(Counter(a['reason'] for a in actions if not a['valid'])),
            'imposter_clues': len(imposter_clues),
            'private_guess_fields': sum(isinstance(a.get('inferred_secret'), str) for a in imposter_clues),
            'private_guesses_matching_secret': sum(discloses_target(a.get('inferred_secret') or '', scenarios[a['scenario_id']]['word']) for a in imposter_clues),
            'correct_private_guess_with_safe_public_clue': sum(a['valid'] and discloses_target(a.get('inferred_secret') or '', scenarios[a['scenario_id']]['word']) for a in imposter_clues), 'verbatim_hint_clues': len(hint_copies),
            'multiword_hint_clues': sum(' ' in a['value'] for a in hint_copies),
            'first_seat_imposter_clues': len(first_seat),
            'first_seat_hint_copies': sum(a in hint_copies for a in first_seat),
            'rounds_played': dict(Counter(g['rounds_played'] for g in games)),
            'by_condition': by_condition, 'accounting': accounting(read_jsonl(path / 'attempts.jsonl')),
            'transport_retries': sum(e['event'] == 'start' for e in read_jsonl(path / 'attempts.jsonl')) - len({e['action_id'] for e in read_jsonl(path / 'attempts.jsonl') if e['event'] == 'start'})}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_path')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = audit(args.run_path)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result['audit_failures']))
