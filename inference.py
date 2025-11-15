import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
import os
from utils import pil_to_tensor, extract_frames
import numpy as np

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Auto download model weights if not found
def download_model():
    url = "https://github.com/ayulockin/AI-vs-Human/raw/main/models/image_model.pth"  # direct link
    save_path = "models/image_model.pth"
    if not os.path.exists(save_path):
        print("Model weights not found. Downloading...")
        os.makedirs("models", exist_ok=True)
        try:
            import urllib.request
            urllib.request.urlretrieve(url, save_path)
            print("Model downloaded successfully!")
        except Exception as e:
            print("Download failed:", e)

def build_image_model(num_classes=2):
    try:
        import timm
        model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=num_classes)
    except Exception:
        model = models.resnet18(pretrained=True)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model

def load_image_model(path='models/image_model.pth'):
    if not os.path.exists(path):
        download_model()
    model = build_image_model()
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval().to(DEVICE)
    return model

_IMG_MODEL = None
def predict_image(image_path):
    global _IMG_MODEL
    if _IMG_MODEL is None:
        _IMG_MODEL = load_image_model()
    img = Image.open(image_path).convert('RGB')
    x = pil_to_tensor(img).to(DEVICE)
    with torch.no_grad():
        logits = _IMG_MODEL(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    idx = int(np.argmax(probs))
    label = 'AI-Generated' if idx==1 else 'Human-Made'
    score = float(probs[idx])
    return label, score

def predict_video(video_path):
    frames = extract_frames(video_path, max_frames=8)
    if len(frames)==0:
        return "Unknown", 0.0
    scores = []
    for f in frames:
        label, score = predict_image_from_pil(f)
        scores.append((label, score))
    ai_probs = [s if l=='AI-Generated' else 1-s for l,s in scores]
    avg_ai = float(np.mean(ai_probs))
    final_label = 'AI-Generated' if avg_ai > 0.5 else 'Human-Made'
    final_score = avg_ai if final_label=='AI-Generated' else 1-avg_ai
    return final_label, final_score

def predict_image_from_pil(pil_img):
    global _IMG_MODEL
    if _IMG_MODEL is None:
        _IMG_MODEL = load_image_model()
    x = pil_to_tensor(pil_img).to(DEVICE)
    with torch.no_grad():
        logits = _IMG_MODEL(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    idx = int(np.argmax(probs))
    label = 'AI-Generated' if idx==1 else 'Human-Made'
    score = float(probs[idx])
    return label, score
