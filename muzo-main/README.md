# Music Genre Classifier Web App

*Developer-oriented structure:* uses a Flask application factory, modular route registration, caching for feature extraction, and external static assets for maintainability.

This repository contains a simple Flask application that allows users to upload an MP3 file and have the genre predicted by a trained machine learning model.

## Features

- Upload `.mp3` songs via form or drag‑&‑drop area
- Shows training genres and displays errors neatly on the page
- Automatically extracts MFCC features with `librosa`
- Predicts genre using a `RandomForestClassifier` trained on your dataset
- Plays the submitted audio and renders a waveform visualization
- **Music maker**: play notes, record compositions, and classify generated melodies on the fly
- Built on Bootstrap for a responsive, professional UI with a dark/light theme
- Animated bars and gradient background for an engaging look
- Simple front-end feedback (loading indicator, responsive layout)

## Setup

## Running Tests

A couple of basic pytest suites are included to verify the Flask app and training script.
Install testing dependencies (already in `requirements.txt`):

```bash
pip install -r requirements.txt
```

Then run:

```bash
pytest
```

The `test_app` module exercises the upload form and error handling; `test_train` makes sure a model file can be produced from minimal audio.

## Setup

1. **Install dependencies**
   ```bash
   pip install flask numpy librosa scikit-learn joblib
   ```

2. **Prepare the dataset**
   - Place audio files **directly** in `dataset/<genre>/` directories (e.g. `dataset/rock/song1.mp3`).  
  Avoid nesting additional subfolders – the training script ignores further subdirectories and only counts files in the top-level genre folders.  
  Example structure:
  ```
  dataset/
    rock/
      track1.mp3
      another.wav
    jazz/
      smooth1.mp3
      upbeat2.mp3
  ```
   - If you just want to try the system immediately, run `python generate_dummy_data.py` to generate a couple of synthetic tracks.
   - The training script will automatically use all available samples when the dataset is very small (no test split), so the resulting model will give the same genre for the same song every time.  As you add more files the script switches to a 20% test split and prints the model accuracy.

3. **Train the model**
   ```bash
   python train_model.py
   ```
   This will create `music_model.pkl` in the project root.

4. **Run the app**
   ```bash
   python app.py
   ```
   The server now starts immediately; the ML model is loaded lazily when you first upload or generate audio, so there’s no startup delay. The home page includes a music maker: you can play notes or generate a random melody, record it, and the recording will automatically play back and be sent to the server for classification. A genre label appears beneath the maker.

   > For production use, avoid the Flask development server. Run the app with a WSGI server such as `gunicorn` or `uwsgi` (e.g. `gunicorn -w 4 app:app`) to gain concurrency and lower latency.
   
   When uploading an MP3 the audio element uses `autoplay`; some browsers block this. If you do not hear anything immediately, click the play button on the control – classification will still occur while the song plays.

**Note:** if a trained model file (`music_model.pkl`) is not present the server will still return a genre by randomly sampling a default list (Pop, Rock, Classical, Hip Hop, Country, Hiphop, Melody). In other words the UI will always display something; real accuracy depends on your dataset and training. Add real audio samples and run `python train_model.py` to remove randomness.

5. **Open** `http://127.0.0.1:5000/` in your browser and upload an MP3.

## Docker (optional)

Build a container for easy deployment:

```bash
docker build -t music-classifier .
docker run -p 5000:5000 -v $(pwd)/dataset:/app/dataset music-classifier
```

This binds the local `dataset` folder so you can retrain and update data from outside the image.

## Customization Ideas

- Add more genres to `genres` list or retrain with more data
- Use a deep-learning model (e.g., CNN on spectrograms) for better accuracy
- Deploy to Heroku/GCP/AWS with static file handling

Enjoy building your music classifier! 🎧