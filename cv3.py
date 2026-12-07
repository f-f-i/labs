import os
import random
import numpy as np
import pandas as pd
import time

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

import albumentations as A
from albumentations.pytorch import ToTensorV2

import segmentation_models_pytorch as smp
from tqdm import tqdm

TRAIN_DIR = "train"
TEST_DIR = "test_64\images"
    
IMG_SIZE = 160
BATCH = 4
EPOCHS = 6
LR = 3e-4  
    
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

IMAGES_DIR = os.path.join(TRAIN_DIR, "images")
MASKS_DIR = os.path.join(TRAIN_DIR, "masks")

class SegmentationDataset(Dataset):
    def __init__(self, filenames, images_dir, masks_dir, transforms=None):
        self.filenames = filenames
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transforms = transforms

    def __len__(self):
        return len(self.filenames)

    def preprocess_mask(self, mask):
        mask = np.asarray(mask).astype(np.float32)
        mask[mask == 1.0] = 1.0
        mask[mask == 2.0] = 0.0
        mask[mask == 3.0] = 0.0
        return mask

    def __getitem__(self, idx):
        name = self.filenames[idx]
        image = np.asarray(Image.open(os.path.join(self.images_dir, name)).convert("RGB"))
        mask_path = os.path.join(self.masks_dir, name.replace(".jpg", ".png").replace(".jpeg", ".png"))
        mask = self.preprocess_mask(Image.open(mask_path))
        
        if self.transforms:
            t = self.transforms(image=image, mask=mask)
            image, mask = t["image"], t["mask"]
        return image, mask


def rle_encode_tensor(mask_tensor):
    if mask_tensor.ndim == 3:
        mask_tensor = mask_tensor.squeeze(0)
    mask = mask_tensor.detach().cpu().numpy().astype(np.uint8)
    if mask.sum() == 0:
        return ""
    
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), rotate=(-10, 10), p=0.5),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])
    
    val_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    filenames = [f for f in os.listdir(IMAGES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(filenames)
    n_train = int(len(filenames) * 0.8)
    train_files, val_files = filenames[:n_train], filenames[n_train:]

    train_ds = SegmentationDataset(train_files, IMAGES_DIR, MASKS_DIR, train_transform)
    val_ds = SegmentationDataset(val_files, IMAGES_DIR, MASKS_DIR, val_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    model = smp.UnetPlusPlus(encoder_name="efficientnet-b1", encoder_weights="imagenet", classes=1, activation=None).to(DEVICE)
    criterion = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)

    def iou_score(pred, target):
        with torch.no_grad():
            p = (pred > 0).float()      
            t = (target > 0.5).float()
            inter = (p * t).sum(dim=(1, 2, 3))
            union = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) - inter
            iou = torch.where(union > 0, inter / union, torch.ones_like(union))
            return iou.mean()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best_val_loss = float("inf")
    
    for epoch in range(EPOCHS):
        model.train()
        t_loss, t_iou = 0.0, 0.0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        for x, y in train_pbar:
            x = x.to(DEVICE)
            y = y.unsqueeze(1).float().to(DEVICE)

            optimizer.zero_grad()
            y_pred = model(x)
            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()

            t_loss += loss.item()
            t_iou += iou_score(y_pred.detach(), y).item()
            train_pbar.set_postfix({"loss": f"{loss.item():.3f}"})

        t_loss /= len(train_loader)
        t_iou /= len(train_loader)

        model.eval()
        v_loss, v_iou = 0.0, 0.0
        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
                x = x.to(DEVICE)
                y = y.unsqueeze(1).float().to(DEVICE)
                y_pred = model(x)
                v_loss += criterion(y_pred, y).item()
                v_iou += iou_score(y_pred, y).item()

        v_loss /= len(val_loader)
        v_iou /= len(val_loader)

        print(f"Epoch {epoch+1:02d} | train loss {t_loss:.4f} iou {t_iou:.4f} | val loss {v_loss:.4f} iou {v_iou:.4f}")

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            torch.save(model.state_dict(), "best_model.pt")
            print("saved best_model.pt")

    model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))
    model.eval()

    def inference(img_rgb):
        orig_h, orig_w = img_rgb.shape[:2]
        
        t = val_transform(image=img_rgb)["image"].unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(t)
            probs = torch.sigmoid(logits)[0, 0]
        
        pred = (probs > 0.4).float().unsqueeze(0).unsqueeze(0)
        pred = F.interpolate(pred, size=(orig_h, orig_w), mode="nearest")
        return pred[0, 0].to(torch.uint8)

    all_masks = []
    test_files = sorted(f for f in os.listdir(TEST_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")) and os.path.isfile(os.path.join(TEST_DIR, f)))

    for name in tqdm(test_files, desc="Predict"):
        path = os.path.join(TEST_DIR, name)
        img = np.asarray(Image.open(path).convert("RGB"))
        pred_mask = inference(img)
        rle_str = rle_encode_tensor(pred_mask)
        
        file_name_png = name.replace(".jpg", ".png").replace(".jpeg", ".png")
        all_masks.append({"FILE_NAME": file_name_png, "TARGET": rle_str})

    df = pd.DataFrame(all_masks, columns=["FILE_NAME", "TARGET"])
    df.to_csv("submission.csv", index=False)
    print(f"Сохранено строк: {len(df)} в submission.csv")


if __name__ == "__main__":
    main()