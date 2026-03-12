import logging
import os
from functools import lru_cache

import numpy as np
import joblib
from flask import Flask, render_template, request, url_for, redirect

# avoid heavy imports at startup; librosa is used only during feature extraction

# path to serialized model file
MODEL_PATH = "music_model.pkl"
model = None
# fallback list of genres used when model is missing or untrained
genres = ["Pop", "Rock", "Classical", "Hip Hop", "Jazz", "Country", "HipHop", "Melody"]


def create_app():
    """Application factory, allows for easier testing and configuration."""
    app = Flask(__name__)

    # keep uploads separate from other static resources
    UPLOAD_FOLDER = os.path.join("static", "uploads")
    app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)

    # configure logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    app.logger.info("Starting Muzo application")

    # note: model will be loaded lazily on first request to keep startup snappy
    # load_model()

    # register routes defined below
    register_routes(app)

    return app



def load_model():
    """Attempt to load the classifier from disk and update global state."""
    global model, genres
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            if hasattr(model, 'classes_'):
                genres = list(model.classes_)
            logging.getLogger(__name__).info(f"Loaded model with genres {genres}")
        except Exception as e:
            logging.getLogger(__name__).warning(f"could not load model {MODEL_PATH}: {e}")
            model = None
            logging.getLogger(__name__).warning("warning: model load failed, falling back to random guesses")
    else:
        logging.getLogger(__name__).warning(f"warning: {MODEL_PATH} not found, falling back to random guesses")


def ensure_model():
    """Load the model once if it hasn't been loaded yet. Safe to call repeatedly."""
    global model
    if model is None:
        load_model()

# helper to extract features from an audio file

@lru_cache(maxsize=128)
def extract_features(file_path, duration=30):
    """Load an audio file (first `duration` seconds) and return mean MFCC features.
    To minimize latency we import librosa lazily and limit the duration.  Results are
    cached so reopening the same file is fast.
    """
    # import locally to keep startup light
    import librosa

    # librosa can be slow; only process a short clip for classification
    audio, sr = librosa.load(file_path, duration=duration)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc.T, axis=0)
    return mfcc_mean.reshape(1, -1)

# route registration lives in helper so it can be reused by factory

def register_routes(app):
    @app.route("/", methods=["GET"])
    def root():
        # redirect to the main analysis page
        return redirect(url_for('analyse'))

    @app.route("/analyse", methods=["GET"])
    def analyse():
        return render_template("analyse.html", active='analyse')

    @app.route('/upload', methods=['POST'])
    def upload():
        if "file" not in request.files:
            return {'error': 'No file part in the request.'}, 400
        
        file = request.files["file"]
        if file.filename == "":
            return {'error': 'No file selected.'}, 400
        
        if not file.filename.lower().endswith(".mp3"):
            return {'error': 'Only .mp3 files are supported.'}, 400

        original_name = file.filename
        filename = os.path.join("uploads", original_name)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], original_name)
        file.save(filepath)

        ensure_model()
        genres_list = genres
        if model is not None and hasattr(model, 'classes_'):
            genres_list = list(model.classes_)

        return {'filepath': filename, 'genres': genres_list}

    @app.route('/create')
    def create():
        # page with music maker only
        return render_template('create.html', active='create')

    @app.route('/classify', methods=['POST'])
    def classify_audio():
        """Endpoint to classify raw audio sent as file data. Returns JSON."""
        if 'file' not in request.files:
            return {'error': 'no file provided'}, 400
        file = request.files['file']
        if file.filename == '':
            return {'error': 'no filename'}, 400
        
        # save to temporary location with proper extension
        import tempfile
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, 'temp_classify_' + str(os.getpid()) + '_' + file.filename)
        
        try:
            file.save(temp_path)
        except Exception as e:
            app.logger.error('file save error %s', e)
            return {'error': f'could not save file: {str(e)}'}, 500
        
        result = None
        try:
            ensure_model()
            if model is not None:
                try:
                    features = extract_features(temp_path)
                    result = model.predict(features)[0]
                    app.logger.info(f'classified as: {result}')
                except Exception as e:
                    app.logger.error('classify error %s', e)
                    return {'error': f'could not classify: {str(e)}'}, 500
            else:
                # no model, return a random guess from fallback genres
                import random
                result = random.choice(genres)
                app.logger.info(f'no model, random guess: {result}')
        finally:
            # cleanup
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except Exception:
                pass
        
        return {'prediction': result}

    @app.route('/predict', methods=['POST'])
    def predict():
        filepath = request.json.get('filepath')
        if not filepath:
            return {'error': 'Filepath is required.'}, 400

        full_path = os.path.join(app.config["UPLOAD_FOLDER"], os.path.basename(filepath))

        if not os.path.exists(full_path):
            return {'error': 'File not found.'}, 404

        ensure_model()
        if model is not None:
            try:
                features = extract_features(full_path)
                prediction = model.predict(features)[0]
                return {'prediction': prediction}
            except Exception as e:
                app.logger.error("prediction error: %s", e)
                return {'error': 'Could not classify the audio file.'}, 500
        else:
            # no model, return random genre to keep interface alive
            import random
            prediction = random.choice(genres)
            return {'prediction': prediction}

    @app.route('/help')
    def help_page():
        """Simple help/instructions page."""
        return render_template('help.html', active='help')

# instantiate application for module-level use
app = create_app()

if __name__ == "__main__":
    app.run(debug=True)