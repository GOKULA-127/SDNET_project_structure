import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

from crack_detection.model import CrackClassifier


# -----------------------------
# Load trained model
# -----------------------------
model = CrackClassifier()
model.load_state_dict(torch.load("sdnet_crack_model.pth", map_location="cpu"))
model.eval()


# -----------------------------
# Image Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])


# -----------------------------
# Input Image
# -----------------------------
image_path = input("Enter image path: ").replace('"','').strip()

image = Image.open(image_path).convert("RGB")
original = np.array(image)

img_tensor = transform(image).unsqueeze(0)


# -----------------------------
# CNN Prediction
# -----------------------------
output = model(img_tensor)

probs = torch.softmax(output, dim=1)

confidence, predicted = torch.max(probs,1)

classes = ["Non-Crack","Crack"]

prediction = classes[predicted.item()]
confidence_score = confidence.item()


# -----------------------------
# Image Processing
# -----------------------------
gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

blur = cv2.GaussianBlur(gray,(7,7),0)

thresh = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    21,
    5
)

kernel = np.ones((3,3),np.uint8)

clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=2)


# -----------------------------
# Remove Noise
# -----------------------------
num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean)

min_area = 300

filtered = np.zeros_like(clean)

for i in range(1, num_labels):
    if stats[i, cv2.CC_STAT_AREA] >= min_area:
        filtered[labels == i] = 255

clean = filtered


# -----------------------------
# Skeletonization
# -----------------------------
size = np.size(clean)

skeleton = np.zeros(clean.shape,np.uint8)

element = cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))

done = False

img = clean.copy()

while(not done):

    eroded = cv2.erode(img,element)

    temp = cv2.dilate(eroded,element)

    temp = cv2.subtract(img,temp)

    skeleton = cv2.bitwise_or(skeleton,temp)

    img = eroded.copy()

    zeros = size - cv2.countNonZero(img)

    if zeros == size:
        done = True


# Make crack thicker
kernel = np.ones((3,3),np.uint8)

clean = cv2.dilate(skeleton,kernel,iterations=2)


# -----------------------------
# Crack Measurements
# -----------------------------
crack_pixels = np.sum(clean > 0)
total_pixels = clean.size

crack_ratio = (crack_pixels / total_pixels) * 100

crack_length = np.sum(clean>0)

distance = cv2.distanceTransform(clean, cv2.DIST_L2, 5)

crack_width = np.max(distance)*2


# -----------------------------
# Severity
# -----------------------------
if crack_ratio < 1:
    severity = "Minor"
elif crack_ratio < 3:
    severity = "Moderate"
else:
    severity = "Severe"


# -----------------------------
# Risk Classification
# -----------------------------
if prediction == "Non-Crack":
    risk = "LOW"

elif crack_ratio > 5 or crack_width > 15:
    risk = "HIGH"

elif crack_ratio > 2 or crack_width > 5:
    risk = "MEDIUM"

else:
    risk = "LOW"


# -----------------------------
# Risk Explanation
# -----------------------------
if risk == "HIGH":
    reason = "Severe crack pattern detected. Structural integrity may be compromised."

elif risk == "MEDIUM":
    reason = "Moderate crack detected indicating structural stress."

else:
    reason = "Minor surface crack."


# -----------------------------
# Growth Rate Based on Severity
# -----------------------------
if severity == "Minor":
    growth_rate = 0.01

elif severity == "Moderate":
    growth_rate = 0.02

else:
    growth_rate = 0.03


# -----------------------------
# Future Crack Prediction
# -----------------------------
crack_30 = crack_ratio*(1+growth_rate)
crack_60 = crack_30*(1+growth_rate)
crack_90 = crack_60*(1+growth_rate)


# -----------------------------
# Crack Overlay
# -----------------------------
overlay = original.copy()

overlay[clean>0] = [255,0,0]

overlay = cv2.addWeighted(original,0.7,overlay,0.3,0)


# -----------------------------
# Structural Risk Map
# -----------------------------
risk_map = cv2.GaussianBlur(clean,(25,25),0)

risk_map = risk_map.astype(np.float32)

if np.max(risk_map)!=0:
    risk_map = risk_map/np.max(risk_map)

risk_map = np.uint8(255*risk_map)

risk_heat = cv2.applyColorMap(risk_map, cv2.COLORMAP_JET)

risk_overlay = cv2.addWeighted(original,0.7,risk_heat,0.3,0)


# -----------------------------
# Visualization
# -----------------------------
fig = plt.figure(figsize=(18,10))

gs = fig.add_gridspec(2,3)

ax1 = fig.add_subplot(gs[0,0])
ax2 = fig.add_subplot(gs[0,1])
ax3 = fig.add_subplot(gs[0,2])

ax1.imshow(original)
ax1.set_title("Original Image")
ax1.axis("off")

ax2.imshow(overlay)
ax2.set_title("Crack Detection")
ax2.axis("off")

ax3.imshow(risk_overlay)
ax3.set_title("Structural Risk Map")
ax3.axis("off")


# -----------------------------
# Report Panel
# -----------------------------
ax_text = fig.add_subplot(gs[1,:])
ax_text.axis("off")

image_name = os.path.basename(image_path)

report = f"""
Image : {image_name}

Prediction : {prediction}   Confidence : {round(confidence_score*100,2)} %

Crack Area : {round(crack_ratio,2)} %
Crack Length : {round(crack_length,2)} px
Crack Width : {round(crack_width,2)} px

Severity : {severity}
Risk Level : {risk}

Reason : {reason}

Future Crack Prediction
30 days : {round(crack_30,2)} %
60 days : {round(crack_60,2)} %
90 days : {round(crack_90,2)} %
"""

ax_text.text(
0.5,0.5,report,
ha="center",
va="center",
fontsize=13,
bbox=dict(facecolor="white",alpha=0.9)
)

plt.tight_layout()

plt.show()