import os
import cv2
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as transforms

from crack_detection.model import CrackClassifier


model = CrackClassifier()
model.load_state_dict(torch.load("sdnet_crack_model.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])


folder = input("Enter folder path with crack images: ")

images = os.listdir(folder)

high = 0
medium = 0
low = 0


for img_name in images:

    path = os.path.join(folder,img_name)

    image = Image.open(path).convert("RGB")

    tensor = transform(image).unsqueeze(0)

    output = model(tensor)

    probs = torch.softmax(output,dim=1)

    confidence, pred = torch.max(probs,1)

    if pred.item()==1:
        risk="CRACK"
    else:
        risk="SAFE"

    print(img_name," -> ",risk)


print("\nBatch Inspection Completed")