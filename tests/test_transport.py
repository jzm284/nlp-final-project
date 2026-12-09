import asyncio

from imposter.transport import DEFAULTS, Pacer


def test_shared_spacing_and_interruptible_wait():
    async def exercise():
        settings = {**DEFAULTS, 'min_interval_seconds': .015}
        halted = asyncio.Event()
        pacer = Pacer(settings, halted)
        starts = []
        async def request():
            await pacer.wait()
            starts.append(pacer.clock())
        await asyncio.gather(*(request() for _ in range(4)))
        assert all(b-a >= .014 for a,b in zip(starts, starts[1:]))
        pacer.rate_limited(600)
        waiting = asyncio.create_task(pacer.wait())
        await asyncio.sleep(0)
        halted.set()
        result = await asyncio.gather(waiting, return_exceptions=True)
        assert isinstance(result[0], RuntimeError)
    asyncio.run(exercise())


def test_shared_cooldown_retry_after_adaptive_and_restart():
    # Fixed fixture so this backoff test is independent of tuned production pacing.
    settings = {**DEFAULTS, 'min_interval_seconds': 1.0}
    clock = lambda: 100
    wall = lambda: 1000
    pacer = Pacer(settings, asyncio.Event(), clock=clock, wall=wall)
    state = pacer.rate_limited(90)
    assert state['cooldown_until_unix'] == 1090 and pacer.domains['global']['interval'] == 2
    state = pacer.rate_limited(400)
    assert state['cooldown_until_unix'] == 1400 and pacer.domains['global']['interval'] == 4
    restored = Pacer(settings, asyncio.Event(), pacer.state(), clock=clock, wall=lambda: 1100)
    assert restored.domains['global']['deadline'] == 400 and restored.domains['global']['interval'] == 4


def test_scoped_limits_and_success_decay():
    now = [100.0]
    pacer = Pacer({**DEFAULTS, 'min_interval_seconds': .001}, asyncio.Event(),
                  clock=lambda: now[0], wall=lambda: now[0])
    limited = pacer.rate_limited(3, scope='model', model='70B')
    assert limited['scope'] == 'model:70B'
    assert pacer.remaining()['model:70B'] == 3
    assert 'model:8B' not in pacer.remaining()
    now[0] = 104
    assert pacer.success('70B')
    assert pacer.domains['model:70B']['strikes'] == 0
    assert pacer.domains['model:70B']['interval'] == .001


def test_legacy_global_deadline_survives_migration():
    clock = lambda: 100
    pacer = Pacer(DEFAULTS, asyncio.Event(),
                  {'cooldown_until_unix': 1300, 'interval_seconds': 1.6, 'rate_limit_count': 4},
                  clock=clock, wall=lambda: 1000)
    assert pacer.remaining()['global'] == 300
    assert pacer.state()['domains']['global']['cooldown_until_unix'] == 1300
