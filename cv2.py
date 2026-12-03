import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
import pandas as pd
from tqdm import tqdm

TRAIN_DIR = r"C:\Users\teten\OneDrive\Рабочий стол\cv\second_task\train"
TEST_DIR  = r"C:\Users\teten\OneDrive\Рабочий стол\cv\second_task\test_new"
EPOCHS = 10
CLASSES = ['panda', 'bear', 'lion', 'deer', 'tiger', 'bird', 'horse', 'dolphin', 'elephant', 'dog', 'zebra', 'giraffe', 'kangaroo', 'cat']
CLASS_TO_IDX = {}
for index, class_name in enumerate(CLASSES):
    CLASS_TO_IDX[class_name] = index


train_tf = transforms.Compose([
    transforms.Resize((224, 224)),     # приводим все картинки к одному размеру
    transforms.RandomHorizontalFlip(), # аугментация (отражение по горизонтали, шанс 50%)
    transforms.ToTensor(),             # превращение картинки в тензор
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]), # стандартизация по каналам
])
# для валидации и теста то же самое, но без аугментаций
test_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Датасет для обучения
class TrainDataset(Dataset):
    def __init__(self, root, transform):
        self.root = root
        self.files = os.listdir(root)
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        label = CLASS_TO_IDX[fname.split('_')[0]]
        img = Image.open(os.path.join(self.root, fname)).convert('RGB')
        return self.transform(img), label # тензор, метка

class TestDataset(Dataset):
    def __init__(self, root, transform):
        self.root = root
        self.files = os.listdir(root)
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        img = Image.open(os.path.join(self.root, fname)).convert('RGB')
        return self.transform(img), fname 


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # кросс-валидация для оценки
    full_ds = TrainDataset(TRAIN_DIR, train_tf)
    n_val = int(len(full_ds) * 0.15)
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val])

    # упаковка в батчи
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)
    test_loader = DataLoader(TestDataset(TEST_DIR, test_tf), batch_size=32, shuffle=False, num_workers=2)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT) # загружаем готовые веса
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES)) # (512, 14)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # рассчет метрики
    def evaluate():
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        return correct / total

    for ep in range(EPOCHS):
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {ep+1}/{EPOCHS}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        print(f"Epoch {ep+1}/{EPOCHS}  loss={running/len(train_ds):.4f}  val_acc={evaluate():.4f}")

    model.eval()
    rows = []
    with torch.no_grad():
        for x, fnames in test_loader:
            x = x.to(device)
            preds = model(x).argmax(1).cpu().numpy()
            for f, p in zip(fnames, preds):
                rows.append({"FILE_NAME": f, "TARGET": int(p)})

    sub = pd.DataFrame(rows)
    sub.to_csv("submission.csv", index=False)
    print("submission.csv сохранён:", sub.shape)


if __name__ == "__main__":
    main()