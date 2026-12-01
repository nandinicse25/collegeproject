"""
Verinews-X: Integration tests for Flask backend (tests/test_api.py)
"""

import json
import pytest
from app import app
from database.db import clear_all_history


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def test_homepage_route(client):
    response = client.get('/')
    assert response.status_code == 200
    assert b"Verinews" in response.data
    assert b"Don't Believe" in response.data


def test_verifier_route(client):
    response = client.get('/verifier')
    assert response.status_code == 200
    assert b"Article Input Console" in response.data


def test_health_check(client):
    response = client.get('/health')
    assert response.status_code == 200
    data = response.get_json()
    assert data['status'] == 'healthy'
    assert data['service'] == 'Verinews-X Backend'


def test_predict_api_success(client):
    payload = {
        'title': 'Scientific Discovery in Deep Space',
        'text': 'Astronomers at the international observatory detected spectral emissions consistent with distant exoplanetary atmospheric composition.'
    }
    response = client.post('/api/predict', json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert data['status'] == 'success'
    assert data['prediction'] in ['REAL', 'FAKE']
    assert 'trust_score' in data
    assert 'probabilities' in data


def test_predict_api_short_text_error(client):
    payload = {'title': 'Short', 'text': 'Too short'}
    response = client.post('/api/predict', json=payload)
    assert response.status_code == 400
    data = response.get_json()
    assert data['status'] == 'error'


def test_predict_api_empty_payload(client):
    response = client.post('/api/predict', json={})
    assert response.status_code == 400
    data = response.get_json()
    assert data['status'] == 'error'


def test_history_api(client):
    # Fetch history
    res = client.get('/api/history')
    assert res.status_code == 200
    data = res.get_json()
    assert data['status'] == 'success'
    assert isinstance(data['history'], list)

    # Clear history
    del_res = client.delete('/api/history')
    assert del_res.status_code == 200
    assert del_res.get_json()['status'] == 'success'

