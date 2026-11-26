import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from preprocess import preprocess_image

class FruitDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.transform = transform

        for cls_name in self.classes:
            cls_path = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_path):
                continue
            for fname in os.listdir(cls_path):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(cls_path, fname), self.class_to_idx[cls_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        # Użycie własnego preprocesingu OpenCV
        img = preprocess_image(path)
        if self.transform:
            img = self.transform(img)
        return img, label

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Urządzenie treningowe: {device}")

    # Augmentacja danych dla zbioru treningowego + normalizacja ImageNet
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_ds = FruitDataset("data/train", transform=train_tf)
    val_ds = FruitDataset("data/val", transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    # Wczytanie przetrenowanego MobileNetV2 i zamrożenie ekstraktora cech
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = False

    # Podmiana ostatniej warstwy na 2 klasy (fresh / rotten)
    model.classifier[1] = nn.Linear(model.last_channel, len(train_ds.classes))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

    epochs = 5
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Walidacja
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (preds == labels).sum().item()

        acc = 100 * correct / max(total, 1)
        print(f"Epoka [{epoch+1}/{epochs}] | Strata: {running_loss/len(train_loader):.4f} | Dokładność (val): {acc:.2f}%")

    os.makedirs("models", exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "classes": train_ds.classes
    }, "models/fruit_quality_mobilenetv2.pth")
    print("Model zapisany w models/fruit_quality_mobilenetv2.pth")

if __name__ == "__main__":
    train()