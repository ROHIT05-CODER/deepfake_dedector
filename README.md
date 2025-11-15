# AI vs Human — Multimedia Authenticity Detection (Demo)

**What this is:** A lightweight demo project to detect whether an uploaded image or short video is AI-generated or human-made.

**Contents**
- `app.py` — Streamlit app for uploading image/video and running inference.
- `models/train_image.py` — Example training script using transfer learning (PyTorch).
- `utils.py` — Preprocessing and helper functions (frame extraction, transforms).
- `inference.py` — Model loading + inference logic for images and videos.
- `requirements.txt` — Python dependencies.
- `sample/` — placeholder folder for sample images/videos you can add.

**How to run (local demo)**
1. Create a virtualenv and install dependencies:
   ```
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Run Streamlit:
   ```
   streamlit run app.py
   ```
3. Upload an image (jpg/png) or a short video (mp4). The app will run a demo prediction.

**Notes**
- This is a demo scaffold. You should add your dataset and train the model using `models/train_image.py`.
- For video support, frames are extracted and averaged for a video-level prediction.
- The training script uses a pretrained EfficientNet-b0 backbone (PyTorch) as an example.
