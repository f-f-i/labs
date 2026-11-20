import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights
from tqdm import tqdm


class TestDataset(torch.utils.data.Dataset):
    def __init__(self, folder, transform):
        self.folder = folder
        self.files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        from PIL import Image
        path = os.path.join(self.folder, self.files[idx])
        img = Image.open(path).convert("RGB")
        return self.transform(img), self.files[idx]


def main():
    DATA_DIR = "dl_lab1"
    TRAIN_DIR = os.path.join(DATA_DIR, "train")
    TEST_DIR = os.path.join(DATA_DIR, "test")
    OUT_CSV = "submission.csv"
    EPOCHS = 5
    BATCH = 32
    LR = 1e-3
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # трансформации
    train_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # датасеты
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    print("Классы:", train_ds.classes)
    print("Индексы:", train_ds.class_to_idx)

    test_ds = TestDataset(TEST_DIR, test_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=2)

    # модель
    model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    # замораживаем все слои backbone
    for p in model.parameters():
        p.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LR)

    # обучение
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        correct = 0
        total = 0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == labels).sum().item()
            total += labels.size(0)
        print(f"Epoch {epoch+1}/{EPOCHS} | loss={total_loss/total:.4f} | acc={correct/total:.4f}")

    # предсказание на test
    model.eval()
    rows = []
    with torch.no_grad():
        for imgs, names in test_loader:
            imgs = imgs.to(DEVICE)
            preds = model(imgs).argmax(1).cpu().numpy()
            for name, p in zip(names, preds):
                rows.append((name, int(p)))

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["FILE_NAME", "TARGET"])
        w.writerows(rows)

    print(f"сохранено {len(rows)} строк в {OUT_CSV}")


if __name__ == "__main__":
    main()