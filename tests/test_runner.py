import asyncio
import copy
import json
from collections import Counter

import httpx
import openai
import pytest

from imposter.analysis import analyze, bootstrap_contrast, export_transcripts, wilson
from imposter.conditions import CONDITIONS, MODELS
from imposter.inference import (BudgetExceeded, Mock, OpenRouter, Paused, Service,
                               provider_options, response_metadata, retryable)
from imposter.runner import run_experiment
from imposter.storage import Store, accounting, read_jsonl


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import socket
    def forbidden(*args, **kwargs):
        raise AssertionError('Tests must never use network')
    monkeypatch.setattr(socket.socket, 'connect', forbidden)


def test_end_to_end_and_resume_all_conditions(tmp_path,config):
    backend=Mock()
    result=run(run_experiment(tmp_path,'all',config,games=2,backend=backend))
    assert result['status']=='complete' and result['completed']==24
    path=tmp_path/'all'
    games=read_jsonl(path/'games.jsonl'); actions=read_jsonl(path/'actions.jsonl')
    assert len(actions)==len(backend.calls)==len(set(backend.calls))
    for g in games:
        aa=[a for a in actions if a['game_id']==g['game_id']]
        assert 10<=len(aa)<=24
        eliminated=set()
        for r in g['rounds']:
            rr=[a for a in aa if a['round']==r['round']]
            for a in rr:
                ctx=json.loads(a['prompt'][1]['content'])
                assert a['player'] not in eliminated
                assert not eliminated & set(ctx['active_players'])
                if a['role']=='imposter': assert 'secret_word' not in ctx
                if a['action']=='VOTE':
                    assert a['value'] != a['player'] and a['value'] not in eliminated
                    assert 'votes' not in ctx['public_history'][-1]
            eliminated.add(r['eliminated'])
        assert g['total_tokens']==sum(a['total_tokens'] for a in aa)
        assert g['correct_votes']==sum(a['role']=='ordinary' and a['action']=='VOTE' and a['value']==g['imposter_id'] for a in aa)
    second=Mock()
    assert run(run_experiment(tmp_path,'all',resume=True,backend=second))['status']=='complete'
    assert second.calls==[]
    assert len(read_jsonl(path/'games.jsonl'))==24
    report=analyze(path,samples=100)
    assert report['complete'] and report['label'].startswith('MOCK')
    assert (path/'analysis/win_rate.png').exists()
    assert (path/'analysis/contrasts.csv').exists()
    assert export_transcripts(path,include_rationales=True)['transcripts']>0


def test_concurrency_does_not_change_results(tmp_path,config):
    def outcomes(cfg,root):
        run(run_experiment(root,'same',cfg,games=2,conditions=['C1','C6','C8']))
        return {g['game_id']:(g['winner'],g['rounds']) for g in read_jsonl(root/'same/games.jsonl')}
    config['concurrency']=1; config['game_workers']=1
    a=outcomes(copy.deepcopy(config),tmp_path/'serial')
    config['concurrency']=8; config['game_workers']=8
    assert a==outcomes(config,tmp_path/'concurrent')


def test_resume_incomplete_game_at_action_boundary(tmp_path,config):
    class FailThird(Mock):
        async def complete(self,*args):
            if len(self.calls)==2: raise RuntimeError('simulated outage')
            return await super().complete(*args)
    config['game_workers']=1
    result=run(run_experiment(tmp_path,'resume',config,games=1,conditions=['C1'],backend=FailThird()))
    assert result['status']=='paused' and result['completed']==0
    saved=read_jsonl(tmp_path/'resume/actions.jsonl')
    assert len(saved)==2
    report=analyze(tmp_path/'resume',samples=100)
    assert not report['complete'] and 'PARTIAL' in report['label']
    backend=Mock()
    result=run(run_experiment(tmp_path,'resume',resume=True,backend=backend))
    assert result['status']=='complete'
    assert not {a['action_id'] for a in saved} & set(backend.calls)
    actions=read_jsonl(tmp_path/'resume/actions.jsonl')
    assert len(actions)==len(set(a['action_id'] for a in actions))
    manifest_path=tmp_path/'resume/manifest.json'
    m=json.loads(manifest_path.read_text()); m['config']['temperature']=1.4
    manifest_path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='changed'):
        run(run_experiment(tmp_path,'resume',resume=True))


def test_invalid_actions_retried_once_and_no_raw_leak(tmp_path,config):
    class Invalid(Mock):
        async def complete(self,*args):
            r=await super().complete(*args)
            r['raw_response']='LEAK_SENTINEL multiple words'
            return r
    b=Invalid(); run(run_experiment(tmp_path,'invalid',config,games=1,conditions=['C1'],backend=b))
    actions=read_jsonl(tmp_path/'invalid/actions.jsonl')
    assert 2 * len(actions)==len(b.calls)
    assert all(a['correction_attempted'] and not a['correction_succeeded'] for a in actions)
    assert all(not a['valid'] for a in actions)
    assert all('LEAK_SENTINEL' not in json.dumps(a['prompt']) for a in actions)
    g=read_jsonl(tmp_path/'invalid/games.jsonl')[0]
    assert g['correct_votes']==0 and g['valid_votes']==0 and g['vote_opportunities']>0
    assert g['invalid_votes']>0 and g['invalid_clues']>0
    assert all(v is None for r in g['rounds'] for v in r['votes'].values())


def live_config(config):
    for route in config['routes'].values():
        route.update(provider_slug='fixture/fp16',provider_name='Fixture',quantization='fp16',
                     input_usd_per_million=1.,output_usd_per_million=2.,verified_at='test-fixture',
                     endpoint_metadata={'supported_parameters':['response_format']})
    return config


def test_budget_stop_and_reservations(tmp_path,config):
    config=live_config(config); config['budget_usd']=.00001
    store=Store(tmp_path/'budget'); backend=Mock(); service=Service(config,backend,store,live=True)
    try:
        with pytest.raises(BudgetExceeded):
            run(service.call([{'role':'system','content':'long'}],'8B','ZS','a','g'))
        assert backend.calls==[] and store.attempts==[]
    finally: store.close()
    attempts=[{'event':'start','attempt_id':'a','reservation_usd':.2},
              {'event':'start','attempt_id':'b','reservation_usd':.1},
              {'event':'end','attempt_id':'b','response':{'actual_cost_usd':.03}},
              {'event':'start','attempt_id':'c','reservation_usd':.2},
              {'event':'end','attempt_id':'c','response':{'estimated_cost_usd':.04}}]
    assert accounting(attempts)['guard_spend_usd']==pytest.approx(.27)
    assert accounting(attempts)['cost_unavailable_attempts']==1


def test_retry_classification_and_replay_durable_response(tmp_path,config,monkeypatch):
    from imposter import inference
    monkeypatch.setattr(inference,'retry_delay',lambda *a: 0)
    request=httpx.Request('POST','https://example.invalid')
    for status in (429,500,502,503,504):
        e=openai.APIStatusError('test',response=httpx.Response(status,request=request),body=None)
        assert retryable(e)
    for status in (400,401,402,403,404,422):
        e=openai.APIStatusError('test',response=httpx.Response(status,request=request),body=None)
        assert not retryable(e)
    error=openai.APIStatusError('test',response=httpx.Response(429,request=request),body=None)
    class FirstFails(Mock):
        def __init__(self): super().__init__(); self.n=0
        async def complete(self,*a):
            self.n+=1
            if self.n==1: raise error
            return await super().complete(*a)
    messages=[{'role':'system','content':'test'},{'role':'user','content':json.dumps({'action':'VOTE','player_id':'P1','active_players':['P1','P2']})}]
    store=Store(tmp_path/'retry')
    backend=FirstFails(); service=Service(config,backend,store)
    response=run(service.call(messages,'8B','ZS','a','g'))
    assert backend.n==2 and response['retry_count']==1
    store.close()
    store=Store(tmp_path/'retry'); backend=Mock(); service=Service(config,backend,store)
    assert run(service.call(messages,'8B','ZS','a','g'))==response
    assert backend.calls==[]
    store.close()


@pytest.mark.parametrize('size', ['8B', '70B'])
@pytest.mark.parametrize('technique', ['ZS', 'FS', 'COT'])
def test_provider_metadata_and_sdk_request(tmp_path,config,monkeypatch,size,technique):
    cfg=live_config(config)
    captured=[]
    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200,json={'id':'gen-test','model':MODELS[size],'provider':'Fixture',
            'choices':[{'index':0,'message':{'role':'assistant','content':'FINAL: familiar'},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':20,'completion_tokens':4,'total_tokens':24,'cost':.000028}})
    monkeypatch.setenv('OPENROUTER_API_KEY','test-no-real-secret')
    async def exercise():
        backend=OpenRouter(cfg)
        await backend.client.close()
        backend.client=openai.AsyncOpenAI(base_url='https://openrouter.ai/api/v1',api_key='test',max_retries=0,
                                        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        r=await backend.complete([{'role':'user','content':'Return JSON'}],size,technique,'a')
        await backend.close()
        return r
    r=run(exercise())
    assert r['actual_cost_usd']==.000028 and r['provider']=='Fixture' and r['total_tokens']==24
    body=captured[0]
    assert body['max_tokens'] == config['cot_max_tokens' if technique == 'COT' else 'max_tokens']
    assert body['temperature']==.6 and body['top_p']==.95 and body['model']==MODELS[size]
    assert body['response_format']=={'type':'json_object'}
    assert body['provider']['allow_fallbacks'] is False and body['provider']['only']==['fixture/fp16']
    assert 'tools' not in body and 'models' not in body and 'seed' not in body
    fallback=response_metadata({'model':MODELS['8B'],'choices':[{'message':{'content':'FINAL: x'}}],
                               'usage':{'prompt_tokens':20,'completion_tokens':4}},cfg['routes']['8B'])
    assert fallback['actual_cost_usd'] is None and fallback['estimated_cost_usd']==pytest.approx(.000028)
    missing=response_metadata({},cfg['routes']['8B'])
    assert missing['actual_cost_usd'] is None and missing['estimated_cost_usd'] is None


def test_route_mismatch_pauses(tmp_path,config):
    cfg=live_config(config)
    store=Store(tmp_path/'mismatch'); service=Service(cfg,Mock(),store,live=True)
    messages=[{'role':'user','content':json.dumps({'action':'VOTE','player_id':'P1','active_players':['P1','P2']})}]
    with pytest.raises(Paused): run(service.call(messages,'8B','ZS','a','g'))
    assert service.halted.is_set() and len(store.attempts)==2
    store.close()


def test_paired_statistics_use_intersection_and_ratios():
    a={'s1':{'winner':'imposter','correct_votes':1,'vote_opportunities':4},
       's2':{'winner':'ordinary','correct_votes':4,'vote_opportunities':8}}
    b={'s1':{'winner':'ordinary','correct_votes':2,'vote_opportunities':4},
       's2':{'winner':'imposter','correct_votes':0,'vote_opportunities':4},
       'extra':{'winner':'imposter','correct_votes':4,'vote_opportunities':4}}
    result=bootstrap_contrast([a,b],[1,-1],'vote_accuracy',500,42)
    assert result['matched_n']==2
    assert result['effect']==pytest.approx(5/12-2/8)
    assert bootstrap_contrast([a,a],[1,-1],'win_rate',500,42)['ci_high']==0
    result=bootstrap_contrast([a,b,a,b],[1,-1,-1,1],'vote_accuracy',500,42)
    assert result['effect']==0 and abs(result['ci_high'])<1e-12
    assert wilson(0,10)[1]>0 and wilson(10,10)[0]<1


def test_store_torn_tail_and_exclusive_lock(tmp_path):
    store=Store(tmp_path/'durable')
    with pytest.raises(ValueError,match='lock'): Store(tmp_path/'durable')
    store.append('events.jsonl',{'event':'saved'})
    store.close()
    with (tmp_path/'durable/events.jsonl').open('ab') as f: f.write(b'{"bad":')
    store=Store(tmp_path/'durable')
    store.append('events.jsonl',{'event':'next'})
    assert store.read('events.jsonl')==[{'event':'saved'},{'event':'next'}]
    store.close()


def test_inflight_cost_reservations_are_global(tmp_path,config):
    cfg=live_config(config)
    messages=[{'role':'system','content':'test'}, {'role':'user','content':json.dumps({'action':'VOTE','player_id':'P1','active_players':['P1','P2']})}]
    class Slow(Mock):
        async def complete(self,*args):
            await asyncio.sleep(.02)
            r=await super().complete(*args)
            r['provider']='Fixture'
            return r
    store=Store(tmp_path/'inflight'); backend=Slow()
    # Allow overlap so this test exercises in-flight reservations, not pacing.
    from imposter.transport import DEFAULTS
    from imposter.storage import atomic_json
    atomic_json(store.path/'transport.json', {**DEFAULTS, 'min_interval_seconds': .001})
    service=Service(cfg,backend,store,True)
    cfg['budget_usd']=service.reserve(messages,'8B','ZS')*1.5
    async def exercise():
        return await asyncio.gather(*(service.call(messages,'8B','ZS',f'a{i}','g') for i in range(5)),return_exceptions=True)
    results=run(exercise())
    assert len(backend.calls)==1
    assert sum(isinstance(x,BudgetExceeded) for x in results)==1
    assert sum(isinstance(x,Paused) for x in results)==4
    assert len([a for a in store.attempts if a['event']=='start'])==1
    store.close()


def test_transient_200_error_and_fatal_stop(tmp_path,config,monkeypatch):
    from imposter import inference
    monkeypatch.setattr(inference,'retry_delay',lambda *a: 0)
    messages=[{'role':'system','content':'test'}, {'role':'user','content':json.dumps({'action':'VOTE','player_id':'P1','active_players':['P1','P2']})}]
    class ErrorResponse(Mock):
        async def complete(self,*args):
            r=await super().complete(*args)
            if len(self.calls)==1:
                r.update(response_error=True,error_status='503',returned_model=None,provider=None)
            return r
    store=Store(tmp_path/'embedded'); backend=ErrorResponse(); service=Service(config,backend,store)
    assert run(service.call(messages,'8B','ZS','a','g'))['retry_count']==1
    assert len(backend.calls)==2
    store.close()
    class Fatal(Mock):
        async def complete(self,*args):
            self.calls.append(args[-1])
            raise openai.APIStatusError('never log sensitive body',response=httpx.Response(402,request=httpx.Request('POST','https://example.invalid')),body=None)
    store=Store(tmp_path/'fatal'); backend=Fatal(); service=Service(config,backend,store)
    with pytest.raises(Paused): run(service.call(messages,'8B','ZS','a','g'))
    assert backend.calls==['a']
    assert 'sensitive body' not in (tmp_path/'fatal/attempts.jsonl').read_text()
    store.close()


def test_resume_partial_vote_batch_preserves_snapshot(tmp_path,config):
    class FailVote(Mock):
        async def complete(self,*args):
            if args[-1].endswith('/VOTE/P2'):
                raise RuntimeError('simulated vote request outage')
            return await super().complete(*args)
    config['game_workers']=1
    result=run(run_experiment(tmp_path,'votes',config,games=1,conditions=['C1'],backend=FailVote()))
    assert result['status']=='paused'
    saved=read_jsonl(tmp_path/'votes/actions.jsonl')
    assert len([a for a in saved if a['action']=='CLUE'])==5
    saved_votes=[a for a in saved if a['action']=='VOTE']
    assert saved_votes
    backend=Mock()
    result=run(run_experiment(tmp_path,'votes',resume=True,backend=backend))
    assert result['status']=='complete'
    assert not {a['action_id'] for a in saved} & set(backend.calls)
    actions=read_jsonl(tmp_path/'votes/actions.jsonl')
    first=[a for a in actions if a['action']=='VOTE' and a['round']==1]
    histories=[json.loads(a['prompt'][1]['content'])['public_history'] for a in first]
    assert all(h==histories[0] for h in histories)
    assert 'votes' not in histories[0][-1]


def test_retry_after_is_respected():
    from imposter.inference import retry_delay
    response=httpx.Response(429,headers={'Retry-After':'90'},request=httpx.Request('POST','https://example.invalid'))
    error=openai.APIStatusError('test',response=response,body=None)
    assert retry_delay(error,1)==90


def test_live_rate_limit_persists_global_cooldown_even_when_paused(tmp_path,config):
    cfg=live_config(config); cfg['max_attempts']=1
    class Limited(Mock):
        async def complete(self,*args):
            self.calls.append(args[-1])
            raise openai.APIStatusError('quota', response=httpx.Response(429,
                headers={'Retry-After':'120'}, request=httpx.Request('POST','https://example.invalid')),body=None)
    store=Store(tmp_path/'cooldown'); backend=Limited(); service=Service(cfg,backend,store,True)
    with pytest.raises(Paused):
        run(service.call([{'role':'user','content':'fixture'}],'8B','ZS','a','g'))
    state=json.loads((store.path/'transport_state.json').read_text())
    import time
    assert state['domains']['model:8B']['cooldown_until_unix']-time.time()>119
    assert state['domains']['model:8B']['interval_seconds']==min(service.pacer.settings['max_interval_seconds'],
                                         2 * service.pacer.settings['min_interval_seconds'])
    assert backend.calls==['a']
    assert any(e['event']=='rate_limit_cooldown' for e in store.read('events.jsonl'))
    restored=Service(cfg,Mock(),store,True)
    assert restored.pacer.remaining()['model:8B']>119
    assert restored.semaphore._value==min(cfg['concurrency'], restored.pacer.settings['max_concurrency'])
    store.close()
