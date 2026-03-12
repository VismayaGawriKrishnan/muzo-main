import os
import io
import pytest
from app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def test_home_get(client):
    # root should redirect to the analyse page
    rv = client.get('/', follow_redirects=True)
    assert rv.status_code == 200
    assert b'Music Genre Classifier' in rv.data
    # make sure external assets are linked
    assert b'<link rel="stylesheet"' in rv.data
    assert b'https://cdn.jsdelivr.net/npm/bootstrap' in rv.data
    assert b'<script src="' in rv.data


def test_upload_no_file(client):
    rv = client.post('/analyse', data={}, follow_redirects=True)
    # handler renders page with error rather than returning HTTP 400
    assert rv.status_code == 200
    assert b'No file part' in rv.data or b'No file selected' in rv.data


def test_upload_invalid_extension(client):
    data = {'file': (io.BytesIO(b"fake data"), 'test.txt')}
    rv = client.post('/analyse', data=data, content_type='multipart/form-data')
    assert rv.status_code == 200
    assert b'Only .mp3 files are supported' in rv.data

# This test requires a small mp3 file; we can generate a silent audio

def test_create_get(client):
    rv = client.get('/create')
    assert rv.status_code == 200
    assert b'Create Your Own Melody' in rv.data
    # ensure recording and download controls are not present
    assert b'Record' not in rv.data
    assert b'Download' not in rv.data


def test_help_get(client):
    rv = client.get('/help')
    assert rv.status_code == 200
    assert b'Help &amp; Instructions' in rv.data


def test_upload_mp3(client, tmp_path):
    # create a minimal mp3 using pydub (if available) or use wav file and rename
    wav_path = tmp_path / "sine.wav"
    from scipy.io.wavfile import write
    import numpy as np
    rate = 22050
    t = np.linspace(0, 1, rate)
    data = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    write(str(wav_path), rate, data)
    # convert to mp3 by copying (model won't actually decode, so rename)
    mp3_path = tmp_path / "test.mp3"
    wav_path.rename(mp3_path)
    with open(mp3_path, 'rb') as f:
        data = {'file': (io.BytesIO(f.read()), 'test.mp3')}
        rv = client.post('/analyse', data=data, content_type='multipart/form-data')
        # should return 200 even if model prediction may be "Could not classify"
        assert rv.status_code == 200
        # the resulting page should include a genre badge indicating a prediction
        assert b'genre-badge' in rv.data or b'Could not classify' in rv.data
