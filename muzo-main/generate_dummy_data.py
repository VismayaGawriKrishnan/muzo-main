import os
import numpy as np
import soundfile as sf

# ensure all genre directories exist and create a simple tone inside each
# scan dataset folder for subdirectories
base = 'dataset'
if not os.path.exists(base):
    os.makedirs(base)

for genre in os.listdir(base):
    genre_path = os.path.join(base, genre)
    if not os.path.isdir(genre_path):
        continue
    # create the directory if it's missing (should already exist)
    os.makedirs(genre_path, exist_ok=True)

    # pick a different frequency per genre for variety
    sr = 22050
    t = np.linspace(0, 1, sr, endpoint=False)
    # simple deterministic mapping by hashing the genre name
    freq = 440 + (hash(genre) % 400)
    audio = 0.5 * np.sin(2 * np.pi * freq * t)
    filename = os.path.join(genre_path, f'{genre}_sample.wav')
    sf.write(filename, audio, sr)
    print(f'created {filename}')
