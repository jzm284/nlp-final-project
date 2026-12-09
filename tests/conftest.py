import json
from pathlib import Path

import pytest

from imposter.trials import load_banks, make_schedule

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    cfg = json.loads((ROOT / 'configs/experiment.json').read_text())
    cfg['words'] = str(ROOT / cfg['words'])
    cfg['demonstrations'] = str(ROOT / cfg['demonstrations'])
    return cfg


@pytest.fixture
def banks(config):
    return load_banks(config['words'], config['demonstrations'])


@pytest.fixture
def scenario(banks):
    return make_schedule(banks[0], 'evaluation', 1, 42)[0]
