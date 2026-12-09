import asyncio
import copy
import json
import shutil
from pathlib import Path

import httpx
import openai
import pytest

from imposter.conditions import CONDITIONS
from imposter.inference import Mock, Service, error_metadata, rate_limit_scope, retry_delay
from imposter.runner import play, prepare
from imposter.storage import Store, accounting, read_jsonl
from imposter.transport import DEFAULTS


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr('socket.socket.connect', lambda *a, **k: (_ for _ in ()).throw(AssertionError('network')))


def test_error_scope_and_retry_hints():
    request = httpx.Request('POST', 'https://example.invalid')
    for source, scope in [('openrouter_in_flight_budget', 'global'),
                          ('upstream_provider_shared_pool', 'global'),
                          ('upstream_model', 'model'), ('', 'model')]:
        body = {'error': {'metadata': {'limit_source': source, 'provider_name': 'Groq',
                                       'raw': 'SECRET', 'remedy_hint': 'SECRET'}}}
        exc = openai.RateLimitError('secret', response=httpx.Response(429, request=request), body=body)
        assert rate_limit_scope(exc) == scope
        assert 'SECRET' not in str(error_metadata(exc))
    exc = openai.RateLimitError('quota', response=httpx.Response(429, request=request,
                                headers={'Retry-After': '120'}), body=None)
    assert retry_delay(exc, 1) == 120
    exc = openai.RateLimitError('quota', response=httpx.Response(429, request=request,
                                headers={'x-ratelimit-reset-tokens': '7.66s'}), body=None)
    assert retry_delay(exc, 1) == 7.66


def test_limited_model_does_not_hold_permit_or_block_other_model(tmp_path, config):
    cfg = copy.deepcopy(config)
    cfg.update(concurrency=1, max_attempts=2)
    for route in cfg['routes'].values():
        route.update(provider_slug='fixture', provider_name='Fixture', quantization='unknown',
                     verified_at='fixture', input_usd_per_million=1., output_usd_per_million=2.,
                     endpoint_metadata={'supported_parameters': ['response_format']})

    class OneLimit(Mock):
        async def complete(self, messages, model, technique, action_id):
            if model == '70B' and action_id not in self.calls:
                self.calls.append(action_id)
                raise openai.RateLimitError('quota', response=httpx.Response(429,
                    request=httpx.Request('POST', 'https://example.invalid')),
                    body={'error': {'metadata': {'limit_source': 'upstream_model'}}})
            result = await super().complete(messages, model, technique, action_id)
            result['provider'] = 'Fixture'
            return result

    async def exercise():
        store = Store(tmp_path/'run')
        backend = OneLimit()
        service = Service(cfg, backend, store, live=True)
        message = [{'role': 'system', 'content': 'fixture'},
                   {'role': 'user', 'content': json.dumps({'action':'VOTE','player_id':'P1',
                                                        'active_players':['P1','P2']})}]
        limited = asyncio.create_task(service.call(message, '70B', 'ZS', 'large', 'g'))
        for _ in range(50):
            if service.waiting_retry:
                break
            await asyncio.sleep(.01)
        assert service.waiting_retry == 1 and service.in_flight == 0
        assert service.semaphore._value == 1
        other = await asyncio.wait_for(service.call(message, '8B', 'ZS', 'small', 'g'), .5)
        assert other['response_error'] is False
        assert not limited.done()
        await asyncio.wait_for(limited, 3)
        assert service.pacer.domains['model:70B']['strikes'] == 0
        assert not service.pacer.remaining()
        assert accounting(store.attempts)['requests'] == 3
        store.close()
    asyncio.run(exercise())


def test_resume_real_format_copy_preserves_completed_records_and_ledger(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = root / 'backups/groq-json-main-pretransport-20261127'
    if not source.is_dir():
        pytest.skip('Production checkpoint backup is unavailable')
    target = tmp_path/'groq-json-main'
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('source'))
    old_games = (target/'games.jsonl').read_bytes()
    old_attempts = (target/'attempts.jsonl').read_bytes()
    old_actions = (target/'actions.jsonl').read_bytes()
    old_validations = (target/'validations.jsonl').read_bytes()
    store = Store(target)
    try:
        manifest, schedule, demos = prepare(store, 'groq-json-main', None, 'evaluation', 100,
                                             list(CONDITIONS), True, resume=True)
        assert len(store.games) == 108
        assert manifest['protocol_hash'] == json.loads((target/'manifest.json').read_text())['protocol_hash']
        scenario = next(s for s in schedule if f"groq-json-main/{s['scenario_id']}/C1" not in store.games)
        cfg = manifest['config']
        backend = Mock()
        service = Service(cfg, backend, store, live=False)
        asyncio.run(play(service, store, scenario, CONDITIONS['C1'], 'groq-json-main', demos))
        assert len(store.games) == 109
        assert (target/'games.jsonl').read_bytes().startswith(old_games)
        assert (target/'attempts.jsonl').read_bytes().startswith(old_attempts)
        assert (target/'actions.jsonl').read_bytes().startswith(old_actions)
        assert (target/'validations.jsonl').read_bytes().startswith(old_validations)
        assert len({g['game_id'] for g in read_jsonl(target/'games.jsonl')}) == 109
        assert accounting(store.attempts)['guard_spend_usd'] >= .260114
    finally:
        store.close()
