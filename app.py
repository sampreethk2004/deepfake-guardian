import os
import tempfile
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from dotenv import load_dotenv

from src.models.model import load_model
from src.utils.utils import preprocess_image


load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH", "models/deepfake_resnet18.pth")
MODEL_DROPOUT = float(os.getenv("MODEL_DROPOUT", "0.3"))
_hidden_env = os.getenv("MODEL_HIDDEN_DIM")
MODEL_HIDDEN_DIM = int(_hidden_env) if _hidden_env else None
MODEL_FREEZE_BACKBONE = os.getenv("MODEL_FREEZE_BACKBONE", "false").lower() in {"1", "true", "yes"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
VIDEO_MAX_FRAMES = int(os.getenv("VIDEO_MAX_FRAMES", "32"))
VIDEO_SAMPLE_EVERY = int(os.getenv("VIDEO_SAMPLE_EVERY", "10"))


st.set_page_config(page_title="Deepfake Detector", page_icon="🕵️")
st.title("Advanced Deepfake Detector")
st.caption("Upload an image or video. Predictions depend on the quality of the trained model.")


def predict_from_images(images: Sequence[Image.Image]) -> Tuple[int, float]:
    if model is None:
        raise RuntimeError("Model must be loaded before predictions.")
    tensors = torch.cat([preprocess_image(img, device=DEVICE) for img in images], dim=0)
    with torch.no_grad():
        logits = model(tensors)
        probs = F.softmax(logits, dim=1)
    mean_probs = probs.mean(dim=0)
    pred_idx = int(mean_probs.argmax().item())
    confidence = float(mean_probs[pred_idx].item())
    return pred_idx, confidence


model: Optional[torch.nn.Module] = None
if os.path.exists(MODEL_PATH):
    model = load_model(
        MODEL_PATH,
        device=DEVICE,
        dropout=MODEL_DROPOUT,
        hidden_dim=MODEL_HIDDEN_DIM,
        freeze_backbone=MODEL_FREEZE_BACKBONE,
    )
else:
    st.warning("Model file not found. Train the model first or update MODEL_PATH in .env.")


uploaded = st.file_uploader(
    "Upload an image or video",
    type=["png", "jpg", "jpeg", "mp4", "mov", "avi", "mkv"],
)

if uploaded and model:
    suffix = Path(uploaded.name).suffix.lower()
    if suffix in IMAGE_EXTS:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded sample", width="stretch")
        pred_idx, conf = predict_from_images([image])
        label = "fake" if pred_idx == 1 else "real"
        st.success(f"Prediction: {label} (confidence {conf:.2%})")
    elif suffix in VIDEO_EXTS:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            video_path = tmp.name

        cap = cv2.VideoCapture(video_path)
        frames: list[Image.Image] = []
        frame_id = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_id % VIDEO_SAMPLE_EVERY == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))
                if len(frames) >= VIDEO_MAX_FRAMES:
                    break
            frame_id += 1
        cap.release()
        os.remove(video_path)

        if not frames:
            st.error("Could not extract frames from the uploaded video.")
        else:
            st.write(f"Sampled {len(frames)} frame(s) from the video for analysis.")
            st.image(frames[0], caption="First sampled frame", width="stretch")
            pred_idx, conf = predict_from_images(frames)
            label = "fake" if pred_idx == 1 else "real"
            st.success(f"Video prediction: {label} (confidence {conf:.2%})")
    else:
        st.error("Unsupported file type. Please upload an image or mp4/mov/avi/mkv video.")
elif uploaded:
    st.error("Model unavailable; please train first.")

# Command to train the model (to be run in the terminal, not in the script)
# .\.venv\Scripts\python.exe -m src.train --data_dir data --epochs 15 --batch_size 32 --lr 5e-5 --dropout 0.4 --hidden_dim 256 --step_size 4 --gamma 0.2
#"C:/advanced deepfake detection/.venv/Scripts/Activate.ps1"
#"C:/advanced deepfake detection/.venv/Scripts/python.exe" -m streamlit run app.py