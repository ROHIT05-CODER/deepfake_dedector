import streamlit as st
from PIL import Image
import tempfile, os
from inference import predict_image, predict_video

st.set_page_config(page_title="AI vs Human Detector", layout="centered")
st.title("AI vs Human — Multimedia Authenticity Detector (Demo)")

st.markdown("Upload an image or a short video (mp4). This demo uses a pretrained model scaffold; train your model for better accuracy.")

uploaded = st.file_uploader("Upload image or video", type=["png","jpg","jpeg","mp4"])
if uploaded:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded.read())
    tfile.flush()
    filename = tfile.name
    ext = os.path.splitext(uploaded.name)[1].lower()
    if ext in [".png",".jpg",".jpeg"]:
        st.image(Image.open(filename), caption="Uploaded", use_column_width=True)
        label, score = predict_image(filename)
        st.success(f"Prediction: **{label}** ({score*100:.2f}%)")
    elif ext == ".mp4":
        st.video(filename)
        label, score = predict_video(filename)
        st.success(f"Prediction: **{label}** ({score*100:.2f}%)")
    else:
        st.error("Unsupported file type.")
