from flask import Flask, render_template, request, Response
import torch
import torchvision
from torchvision import transforms
from torch import nn
from PIL import Image
import cv2
import mediapipe as mp
from torchvision.datasets import ImageFolder

app = Flask(__name__)

# -------------------------
# Device
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Load Classes
# -------------------------
classes = ImageFolder("dataset").classes

# -------------------------
# Load ViT Model
# -------------------------
model = torchvision.models.vit_b_16(weights=None)
model.heads.head = nn.Linear(model.heads.head.in_features, len(classes))
model.load_state_dict(
    torch.load("model/vit_asl_letters_numbers.pth", map_location=device)
)
model.eval().to(device)

# -------------------------
# Transform (same as training)
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------------------------
# MediaPipe Hands (GLOBAL)
# -------------------------
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8), # Index
    (5, 9), (9, 10), (10, 11), (11, 12), # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # Pinky
]

# -------------------------
# Webcam (Removed backend capture to use frontend capture)
# -------------------------
# camera = cv2.VideoCapture(0)

# -------------------------
# Draw landmarks on full frame
# -------------------------
def draw_landmarks_on_frame(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    detection_result = detector.detect(mp_image)

    if not detection_result.hand_landmarks:
        return None

    h, w, _ = frame.shape
    for hand_landmarks in detection_result.hand_landmarks:
        # Draw connections
        for connection in HAND_CONNECTIONS:
            p1 = hand_landmarks[connection[0]]
            p2 = hand_landmarks[connection[1]]
            x1, y1 = int(p1.x * w), int(p1.y * h)
            x2, y2 = int(p2.x * w), int(p2.y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
            
        # Draw joints
        for landmark in hand_landmarks:
            x, y = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

    return frame

# -------------------------
# Routes
# -------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["GET", "POST"])
def upload():
    prediction = None

    if request.method == "POST":
        file = request.files["image"]
        img = Image.open(file).convert("RGB")
        img = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img)
            pred = torch.argmax(output, dim=1).item()

        prediction = classes[pred]

    return render_template("upload.html", prediction=prediction)

import base64
import numpy as np

@app.route("/process_frame", methods=["POST"])
def process_frame():
    data = request.json.get('image')
    if not data:
        return {"error": "No image provided"}, 400

    # Decode base64 image
    encoded_data = data.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Process frame
    overlay_frame = draw_landmarks_on_frame(frame)
    label = "No hand"

    if overlay_frame is not None:
        img_rgb = cv2.cvtColor(overlay_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        img = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img)
            pred = torch.argmax(output, dim=1).item()

        label = classes[pred]

        cv2.putText(
            overlay_frame,
            label,
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.8,
            (0, 255, 0),
            3
        )
    else:
        overlay_frame = frame

    # Encode back to base64
    _, buffer = cv2.imencode('.jpg', overlay_frame)
    jpg_as_text = base64.b64encode(buffer).decode('utf-8')

    return {"image": "data:image/jpeg;base64," + jpg_as_text, "label": label}

@app.route("/camera")
def camera_page():
    return render_template("camera.html")

# Removed /video_feed route as we now use /process_frame

# -------------------------
if __name__ == "__main__":
    app.run(debug=True)
