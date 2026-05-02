import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from crack_detection.dataset import SDNETDataset
from crack_detection.model import CrackClassifier


def train():

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", DEVICE)

    dataset = SDNETDataset("data/sdnet")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    print("Training samples:", train_size)
    print("Validation samples:", val_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )

    model = CrackClassifier().to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    EPOCHS = 10

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0

        for batch_idx, (images, labels) in enumerate(train_loader):

            images = images.to(DEVICE)
            labels = labels.long().to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # Print progress every 100 batches
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | Loss {loss.item():.4f}")

        avg_loss = running_loss / len(train_loader)

        print(f"\nEpoch [{epoch+1}/{EPOCHS}] Training Loss: {avg_loss:.4f}")

        # Validation
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                _, predicted = torch.max(outputs.data, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total

        print("Validation Accuracy:", round(accuracy, 2), "%")

    torch.save(model.state_dict(), "sdnet_crack_model.pth")

    print("\nTraining Complete")
    print("Model saved as: sdnet_crack_model.pth")


if __name__ == "__main__":
    train()