"""
tests/test_r33_worker_date.py
=============================
R33: the live run's pool workers must use the slate date the main program set (for example
with --date), not the date they work out themselves when they import the module.

Real worker processes, no database or network: the worker only returns its date.
"""
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pytest

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from etl import live_ingestion as li

PAST = '2026-12-05'


def test_workers_get_the_main_programs_date(monkeypatch):
    monkeypatch.setattr(li, 'CURRENT_GAME_DATE', PAST)
    with li.worker_pool(max_workers=2) as ex:
        assert [f.result() for f in [ex.submit(li._worker_date) for _ in range(4)]] == [PAST] * 4


@pytest.mark.skipif(multiprocessing.get_start_method() == 'fork',
                    reason='with fork the workers copy the parent, so the old pool was right')
def test_the_old_pool_did_not(monkeypatch):
    """The bug: a plain pool's workers import the module and take today's date."""
    monkeypatch.setattr(li, 'CURRENT_GAME_DATE', PAST)
    with ProcessPoolExecutor(max_workers=1) as ex:
        assert ex.submit(li._worker_date).result() != PAST


def test_live_run_uses_the_pool_helper():
    with open(os.path.join(MODEL_DIR, 'etl', 'live_ingestion.py'), encoding='utf-8') as f:
        src = f.read()
    body = src[src.index('def generate_todays_projections'):src.index('class TeeLogger')]
    assert 'worker_pool()' in body and 'ProcessPoolExecutor(' not in body
