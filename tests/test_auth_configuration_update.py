"""Authentication regression without starting model task workers or schedulers."""
import base64
import hashlib
import hmac
import json
import os
import subprocess
import sys
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
import auth


def token(role=2, expired=False):
    encode = lambda value: base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip('=')
    head = encode({'alg': 'HS256', 'typ': 'JWT'})
    payload = encode({'sub': 'isolated-user', 'role': role, 'exp': time.time() + (-10 if expired else 60)})
    signature = hmac.new(auth.JWT_SECRET.encode(), f'{head}.{payload}'.encode(), hashlib.sha256).digest()
    return f'{head}.{payload}.' + base64.urlsafe_b64encode(signature).decode().rstrip('=')


@pytest.mark.parametrize('secret', [None, '', 'short', 'x' * 31])
def test_unconfigured_or_short_secret_fails_closed(secret):
    env = dict(os.environ)
    if secret is None:
        env.pop('JWT_SECRET', None)
    else:
        env['JWT_SECRET'] = secret
    process = subprocess.run([sys.executable, '-B', '-c', 'import auth'], env=env, capture_output=True, text=True, timeout=20)
    assert process.returncode != 0
    assert 'JWT_SECRET' in process.stderr and '32' in process.stderr


def test_valid_token_and_expiration_are_checked():
    assert auth.decode_hs256(token())['role'] == 2
    with pytest.raises(ValueError, match='expired'):
        auth.decode_hs256(token(expired=True))
    with pytest.raises(ValueError, match='signature'):
        auth.decode_hs256(token()[:-6] + 'AAAAAA')


def test_roles_and_health_allowlist_are_retained():
    app = FastAPI()
    auth.install_auth(app, [('/protected', 2)])
    app.add_api_route('/protected', lambda: {'ok': True})
    app.add_api_route('/api/health', lambda: {'ok': True})
    client = TestClient(app)
    try:
        assert client.get('/api/health').status_code == 200
        assert client.get('/protected').status_code == 401
        assert client.get('/protected', headers={'Authorization': 'Bearer ' + token(role=1)}).status_code == 403
        assert client.get('/protected', headers={'Authorization': 'Bearer ' + token()}).status_code == 200
        assert client.get('/protected', headers={'Authorization': 'Bearer ' + token(expired=True)}).status_code == 401
    finally:
        client.close()
