import copy
import json

import pytest

from imposter.cli import main
from imposter.conditions import MODELS
from imposter.inference import validate_config
from imposter.providers import freeze, pin
from imposter.runner import prepare
from imposter.storage import Store, atomic_json


def inventory():
    return {'retrieved_at':'fixture', 'models':{size:{'endpoints':[{
        'tag':'fixture/fp16','provider_name':'Fixture','model_id':model,'quantization':'fp16','status':0,
        'max_completion_tokens':4096,'supported_parameters':['temperature','top_p','max_tokens','response_format'],
        'pricing':{'prompt':'0.0000001','completion':'0.0000002'}}]} for size,model in MODELS.items()}}


def test_verified_pinning_and_review_receipt(tmp_path,config):
    with pytest.raises(ValueError,match='Pin verified'): validate_config(config,live=True)
    with pytest.raises(ValueError,match='unique'): pin(config,inventory(),'8B','guessed')
    bad=inventory(); bad['models']['8B']['endpoints'][0]['supported_parameters']=['temperature']
    with pytest.raises(ValueError,match='parameters'): pin(config,bad,'8B','fixture/fp16')
    for size in MODELS: pin(config,inventory(),size,'fixture/fp16')
    validate_config(config,live=True)
    assert config['routes']['8B']['input_usd_per_million']==pytest.approx(.1)
    with pytest.raises(ValueError,match='Review'): freeze(config,False)
    receipt=freeze(config,True,games=1,conditions=['C1'])
    atomic_json(tmp_path/'freeze.json',receipt)
    store=Store(tmp_path/'reviewed')
    manifest,schedule,demos=prepare(store,'reviewed',config,'evaluation',1,['C1'],True,freeze=tmp_path/'freeze.json')
    assert manifest['review_receipt']['author_reviewed'] and len(schedule)==1
    store.close()
    store=Store(tmp_path/'wrongsize')
    with pytest.raises(ValueError,match='Sample size'):
        prepare(store,'wrongsize',config,'evaluation',2,['C1'],True,freeze=tmp_path/'freeze.json')
    store.close()
    store=Store(tmp_path/'changed')
    config['temperature']=.7
    with pytest.raises(ValueError,match='does not match'):
        prepare(store,'changed',config,'evaluation',1,['C1'],True,freeze=tmp_path/'freeze.json')
    store.close()


def test_no_inference_without_explicit_mode_and_no_resume_overrides():
    with pytest.raises(SystemExit): main(['run','--run-id','bad'])
    assert main(['run','--mock','--resume','--run-id','bad','--temperature','.9'])==2
    assert main(['run','--live','--games','1','--run-id','bad'])==2


def test_json_mode_capability_required_in_pin_and_live_config(config):
    data = inventory()
    for size in MODELS:
        pin(config, data, size, 'fixture/fp16')
    config['routes']['8B']['endpoint_metadata']['supported_parameters'].remove('response_format')
    with pytest.raises(ValueError, match='8B.*response_format'):
        validate_config(config, live=True)
    with pytest.raises(ValueError, match='8B.*response_format'):
        pin(config, data, '8B', 'fixture/fp16')


def test_discovered_deepinfra_metadata_matches_discovery_and_pin(config, monkeypatch, tmp_path, capsys):
    from pathlib import Path
    from imposter import providers
    saved = json.loads((Path(__file__).parent / 'fixtures/deepinfra_endpoints.json').read_text())
    async def discover_fixture():
        return copy.deepcopy(saved)
    monkeypatch.setattr(providers, 'discover', discover_fixture)
    assert main(['providers', '--output', str(tmp_path/'endpoints.json')]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown['endpoints']['8B'][0]['eligible_for_pinning'] is True
    large = shown['endpoints']['70B'][0]
    assert large['status'] == -2 and not large['eligible_for_pinning']
    assert len(large['validation_issues']) == 1  # tags/models/parameters/prices all match
    pin(config, saved, '8B', 'deepinfra/fp8')
    with pytest.raises(ValueError, match="70B.*deepinfra/turbo.*DeepInfra.*status=-2"):
        pin(config, saved, '70B', 'deepinfra/turbo')
    output = tmp_path/'pinned.json'
    assert main(['pin', '--small', 'deepinfra/fp8', '--large', 'deepinfra/turbo', '--output', str(output)]) == 2
    assert not output.exists()
    assert 'status=-2' in capsys.readouterr().err
    # Explicitly simulated recovery: same models, tags and provider; status alone changes.
    saved['models']['70B']['endpoints'][0]['status'] = 0
    pin(config, saved, '70B', 'deepinfra/turbo')
    validate_config(config, live=True)
    from imposter.inference import provider_options
    assert provider_options(config['routes']['70B'])['allow_fallbacks'] is False
    assert config['routes']['70B']['provider_slug'] == 'deepinfra/turbo'


@pytest.mark.parametrize('status', [None, -2, -5, '0', False])
def test_unknown_or_nonzero_endpoint_status_not_treated_as_healthy(config, status):
    data = inventory()
    data['models']['8B']['endpoints'][0]['status'] = status
    with pytest.raises(ValueError, match='8B.*fixture/fp16.*status='):
        pin(config, data, '8B', 'fixture/fp16')
