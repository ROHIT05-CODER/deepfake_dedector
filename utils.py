import cv2
import numpy as np
from torchvision import transforms
from PIL import Image

def extract_frames(video_path, max_frames=16, resize=(224,224)):
    """Extract up to max_frames evenly spaced frames from a video."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return frames
    indices = np.linspace(0, max(0,total-1), min(max_frames, total)).astype(int)
    idx_set = set(indices.tolist())
    i = 0
    ret = True
    while ret and len(frames) < len(idx_set):
        ret, frame = cap.read()
        if not ret:
            break
        if i in idx_set:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, resize)
            frames.append(Image.fromarray(frame))
        i += 1
    cap.release()
    return frames

def pil_to_tensor(img, size=(224,224)):
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return transform(img).unsqueeze(0)  # 1 x C x H x W
