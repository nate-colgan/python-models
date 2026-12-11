"""Batch queue (thermal/batch.py run_queue / queue_status): batches run in order, each with its own log; a batch
that crashes is logged and the queue goes on. run_cases is stubbed: nothing is optimized."""
import json
import os

from thermal import batch as B


def test_run_queue_order_and_failure(tmp_path, monkeypatch):
    logs = [str(tmp_path / f'batch_20261211_000000_q{k}_b{k}.log') for k in (1, 2, 3)]
    q = tmp_path / 'queue_20261211_000000.json'
    q.write_text(json.dumps(dict(
        batches=[dict(name=f'b{k}', cases=[dict(scenario='NOAK', price=25.0, tag=f'x{k}')], settings={'k': k}, log=lg)
                 for k, lg in zip((1, 2, 3), logs)],
        base_cfg={}, opt_inputs={}, lead_inputs={}, lead_table=None)))
    ran = []

    def fake_run_cases(cases, base_cfg, opt_inputs, lead_inputs, lead_table, settings=None, log=None):
        ran.append(settings['k'])
        if settings['k'] == 2:
            raise RuntimeError('boom')
        B._say(log, 'batch done in 0.0 h')

    monkeypatch.setattr(B, 'run_cases', fake_run_cases)
    B.run_queue(str(q))
    assert ran == [1, 2, 3]                                   # batch 2 crashed, batch 3 still ran
    for lg in logs:
        assert os.path.exists(lg.replace('.log', '.pid'))
        assert B.status(lg)['state'] == 'done'
    assert 'FAILED' in open(logs[1], encoding='utf-8').read()
    st = B.queue_status(str(q))                               # no queue pid file: not alive, every batch done
    assert st['state'] == 'done'
    assert st['text'].count(': done (1 cases)') == 3


def test_queue_status_queued_and_stopped(tmp_path):
    logs = [str(tmp_path / f'batch_20261211_000000_q{k}_b{k}.log') for k in (1, 2)]
    q = tmp_path / 'queue_20261211_000000.json'
    q.write_text(json.dumps(dict(batches=[dict(name=f'b{k}', cases=[{}], settings={}, log=lg)
                                          for k, lg in zip((1, 2), logs)],
                                 base_cfg={}, opt_inputs={}, lead_inputs={}, lead_table=None)))
    B._say(logs[0], 'batch done in 0.0 h')
    st = B.queue_status(str(q))                               # process gone before batch 2 started
    assert st['state'] == 'stopped'
    assert 'b2: not run' in st['text']
