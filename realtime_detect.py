import cv2
import torch
import torchvision
from torchvision import transforms
from torch import nn
import mediapipe as mp
from PIL import Image
from torchvision.datasets import ImageFolder

# -------------------------------
# Device
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# Load classes from dataset
# -------------------------------
classes = ImageFolder("dataset").classes

# -------------------------------
# Load ViT model
# -------------------------------
model = torchvision.models.vit_b_16(weights=None)
model.heads.head = nn.Linear(
    model.heads.head.in_features,
    len(classes)
)
model.load_state_dict(
    torch.load("model/vit_asl_letters_numbers.pth", map_location=device)
)
model.eval().to(device)

# -------------------------------
# MediaPipe Hands (INIT FIRST)
# -------------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# -------------------------------
# Draw landmarks on full frame
# -------------------------------
def draw_landmarks_on_frame(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if not results.multi_hand_landmarks:
        return None

    for hand_landmarks in results.multi_hand_landmarks:
        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_draw.DrawingSpec(color=(0, 0, 255), thickness=3, circle_radius=4),
            mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2)
        )

    return frame

# -------------------------------
# Image transform (same as training)
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------------------------------
# Webcam
# -------------------------------
cap = cv2.VideoCapture(0)
print("🔴 Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Draw landmarks on full frame
    overlay_frame = draw_landmarks_on_frame(frame)

    if overlay_frame is not None:
        img_rgb = cv2.cvtColor(overlay_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        img = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img)
            pred = torch.argmax(output, dim=1).item()

        label = classes[pred]

        cv2.putText(
            frame,
            label,
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.8,
            (0, 255, 0),
            3
        )

    cv2.imshow("ASL Realtime Detection (ViT + MediaPipe)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
