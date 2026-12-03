import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

# КОНСТАНТЫ И КЛАССЫ
SEED = 42
TRAIN_DIR = r"C:\Users\teten\OneDrive\Рабочий стол\cv\first_task\train"
TEST_DIR  = r"C:\Users\teten\OneDrive\Рабочий стол\cv\first_task\test"
TRAIN_CSV = r"C:\Users\teten\OneDrive\Рабочий стол\cv\first_task\train.csv"
TEMPLATE_CSV = r"C:\Users\teten\OneDrive\Рабочий стол\cv\first_task\_yandex_submit_cv1.csv"

CLASSES = ["airplane", "automobile", "bird", "cat", "deer"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

IMG_SIZE = 32
BATCH_SIZE = 128
EPOCHS = 40
LR = 1e-3
VAL_FRAC = 0.1
NUM_WORKERS = 0


class ImageDataset(Dataset):
    def __init__(self, df, img_dir, transform=None, has_labels=True):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.has_labels = has_labels

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = os.path.join(self.img_dir, row["file_name"])
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        if self.has_labels:
            label = CLASS_TO_IDX[row["class"]]
            return img, label
        return img, row["file_name"]


class SimpleCNN(nn.Module):

    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            # 32x32
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 16x16

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 8x8

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 4x4
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate(model, loader, criterion, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            loss_sum += loss.item() * imgs.size(0)
            preds = out.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # трансформации
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(IMG_SIZE, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    # загрузка train.csv и чистка
    train_df = pd.read_csv(TRAIN_CSV)
    print("Исходный train:", len(train_df))

    train_df = train_df[train_df["class"].isin(CLASSES)]
    train_df = train_df.drop_duplicates(subset=["file_name"], keep="first")
    train_df = train_df.reset_index(drop=True)
    print("После удаления дубликатов:", len(train_df))
    print(train_df["class"].value_counts())

    # стратифицированный split train/val
    val_parts, train_parts = [], []
    for c in CLASSES:
        sub = train_df[train_df["class"] == c].sample(frac=1.0, random_state=SEED)
        n_val = int(len(sub) * VAL_FRAC)
        val_parts.append(sub.iloc[:n_val])
        train_parts.append(sub.iloc[n_val:])
    train_split = pd.concat(train_parts).reset_index(drop=True)
    val_split   = pd.concat(val_parts).reset_index(drop=True)
    print("Train:", len(train_split), "Val:", len(val_split))

    train_ds = ImageDataset(train_split, TRAIN_DIR, train_tf, has_labels=True)
    val_ds   = ImageDataset(val_split, TRAIN_DIR, val_tf, has_labels=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # модель, лосс, оптимизатор
    model = SimpleCNN(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # обучение
    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            seen += imgs.size(0)
        scheduler.step()

        train_loss = running_loss / seen
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:02d}/{EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    print("Best val acc:", best_val_acc)
    model.load_state_dict(best_state)
    model.to(device)

    # предсказание на тесте
    template = pd.read_csv(TEMPLATE_CSV, header=None, names=["file_name", "class"])
    test_files = template["file_name"].tolist()
    print("Всего тестовых файлов в шаблоне:", len(test_files))

    test_df = pd.DataFrame({"file_name": test_files,"class": ["deer"] * len(test_files)})
    test_ds = ImageDataset(test_df, TEST_DIR, val_tf, has_labels=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model.eval()
    pred_classes = []
    with torch.no_grad():
        for imgs, _ in test_loader:
            imgs = imgs.to(device)
            preds = model(imgs).argmax(1).cpu().numpy()
            pred_classes.extend(preds)

    submission = pd.DataFrame({
        "file_name": test_files,
        "class": [IDX_TO_CLASS[i] for i in pred_classes],
    })

    submission.to_csv("submission.csv", index=False, header=False, encoding="utf-8")
    print("Сохранено submission.csv, строк:", len(submission))
    print(submission.head())

if __name__ == "__main__":
    main()