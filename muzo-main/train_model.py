import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

DATASET_PATH = "dataset"

X = []
y = []

# recursively walk the dataset directory
for root, dirs, files in os.walk(DATASET_PATH):
    # determine genre label from the immediate subfolder beneath DATASET_PATH
    rel = os.path.relpath(root, DATASET_PATH)
    if rel == ".":
        # top-level folder ("dataset" itself); skip
        continue
    genre = rel.split(os.sep)[0]

    for file in files:
        file_path = os.path.join(root, file)
        try:
            audio, sr = librosa.load(file_path, duration=30)
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc.T, axis=0)

            X.append(mfcc_mean)
            y.append(genre)
        except Exception as e:
            print("Error loading", file_path, "->", e)

# report found samples
print(f"Found {len(X)} audio files across genres: {set(y)}")

if len(X) == 0:
    print("No audio files found in the dataset. Please add mp3/wav files to the genre folders before training.")
    import sys
    sys.exit(1)

X = np.array(X)
y = np.array(y)

# if dataset is small we avoid splitting so the model sees every sample
if len(X) > 1:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
else:
    X_train, y_train = X, y
    X_test, y_test = None, None

model = RandomForestClassifier()
model.fit(X_train, y_train)

if X_test is not None and len(X_test) > 0:
    accuracy = model.score(X_test, y_test)
    print("Model Accuracy:", accuracy)
else:
    print("Model trained on all samples (no test split)")

joblib.dump(model, "music_model.pkl")
print("Model saved as music_model.pkl")