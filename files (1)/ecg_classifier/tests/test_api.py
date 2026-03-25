import os, sys, importlib
import json

test_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if test_root not in sys.path:
    sys.path.insert(0, test_root)

app_mod = importlib.import_module('app')
app = app_mod.app


def test_health():
    client = app.test_client()
    r = client.get('/health')
    assert r.status_code == 200
    data = r.get_json()
    assert 'details' in data


def test_demo_ecg():
    client = app.test_client()
    r = client.get('/demo_ecg')
    assert r.status_code == 200
    data = r.get_json()
    assert 'signal' in data and 'prediction' in data and 'plot' in data
