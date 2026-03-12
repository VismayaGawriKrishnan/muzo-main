import os
import shutil
import joblib
from train_model import DATASET_PATH


def test_training_creates_model(tmp_path, monkeypatch):
    # copy dummy audio from existing dataset if present
    # ensure there's at least one file in each genre
    import numpy as np
    from scipy.io.wavfile import write
    sr = 22050
    t = np.linspace(0,1,sr)
    for genre in ['rock','jazz']:
        genre_dir = tmp_path / DATASET_PATH / genre
        genre_dir.mkdir(parents=True, exist_ok=True)
        arr = (0.1 * np.sin(2*np.pi*440*t)).astype(np.float32)
        write(str(genre_dir / 'sample.wav'), sr, arr)
    # monkeypatch the path constant to point to tmp dataset
    monkeypatch.setattr('train_model.DATASET_PATH', str(tmp_path / DATASET_PATH))
    # run training
    import train_model
    train_model.__name__ = 'train_model'
    # after execution, model file should exist in cwd
    assert os.path.exists('music_model.pkl')
    # cleanup
    if os.path.exists('music_model.pkl'):
        os.remove('music_model.pkl')
