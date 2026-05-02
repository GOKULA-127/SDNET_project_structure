import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class CrackDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []

        crack_dir = os.path.join(root_dir, "crack")
        noncrack_dir = os.path.join(root_dir, "noncrack")

        # Load crack images
        for img in os.listdir(crack_dir):
            if img.endswith(".jpg") or img.endswith(".png"):
                self.images.append(os.path.join(crack_dir, img))
                self.labels.append(1)

        # Load non-crack images
        for img in os.listdir(noncrack_dir):
            if img.endswith(".jpg") or img.endswith(".png"):
                self.images.append(os.path.join(noncrack_dir, img))
                self.labels.append(0)

    def __len__(self):

        return len(self.images)

    def __getitem__(self, idx):

        img_path = self.images[idx]

        image = Image.open(img_path).convert("RGB")

        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


# -----------------------------
# Training Transform (with augmentation)
# -----------------------------

train_transform = transforms.Compose([

    transforms.Resize((224,224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(15),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    transforms.ToTensor()
])


# -----------------------------
# Validation Transform
# -----------------------------

val_transform = transforms.Compose([

    transforms.Resize((224,224)),

    transforms.ToTensor()
])