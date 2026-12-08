import csv
from pathlib import Path

import albumentations as A
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "train"
VALID_DIR = ROOT / "valid"
TEST_DIR = ROOT / "test"
SUBMISSION = ROOT / "submission.csv"

IMG_SIZE = 640
BATCH = 2
EPOCHS = 15
LR = 3e-4
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
THRESHOLDS = np.arange(4, 17) / 20


class SegmentationDataset(Dataset):
    def __init__(self, folder, transform, training=False):
        self.images = image_paths(folder / "images")
        self.labels = folder / "labels"
        self.transform = transform
        self.training = training

    def __len__(self):
        return len(self.images)

    def boxes(self, index, width, height):
        label = self.labels / f"{self.images[index].stem}.txt"
        boxes = []
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                cls, x, y, w, h = map(float, line.split())
                if cls == 0:
                    boxes.append((int((x - w / 2) * width), int((y - h / 2) * height), int((x + w / 2) * width), int((y + h / 2) * height)))
        return boxes

    def __getitem__(self, index):
        image = open_image(self.images[index])
        height, width = image.shape[:2]
        mask = Image.new("L", (width, height))
        draw = ImageDraw.Draw(mask)
        for box in self.boxes(index, width, height):
            draw.ellipse(box, fill=1)
        mask = np.array(mask)

        if self.training:
            sample = self.transform(image=image, mask=mask)
            return sample["image"], sample["mask"]

        return self.transform(image=image)["image"], mask


def image_paths(folder):
    paths = sorted(path for path in folder.iterdir()
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"В папке {folder} нет снимков")
    return paths


def open_image(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def rle_encode(mask):
    pixels = np.concatenate(([False], mask.ravel(order="F"), [False]))
    runs = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def dice(pred, truth):
    total = np.count_nonzero(pred) + np.count_nonzero(truth)
    return 2 * np.count_nonzero(pred & truth) / total if total else 1.0


def size_report(dataset, records, base_threshold, extended_threshold):
    groups = {name: [] for name in ("Small", "Medium", "Large")}
    for index, (truth, base_probs, extended_probs) in enumerate(records):
        height, width = truth.shape
        base_pred = base_probs >= base_threshold
        extended_pred = extended_probs >= extended_threshold

        for x1, y1, x2, y2 in dataset.boxes(index, width, height):
            margin = max(3, max(x2 - x1, y2 - y1) // 4)
            left, right = max(0, x1 - margin), min(width, x2 + margin + 1)
            top, bottom = max(0, y1 - margin), min(height, y2 + margin + 1)
            if left >= right or top >= bottom:
                continue

            region = np.s_[top:bottom, left:right]
            mask = Image.new("L", (right - left, bottom - top))
            ImageDraw.Draw(mask).ellipse((x1 - left, y1 - top, x2 - left, y2 - top), fill=1)
            target = np.asarray(mask, dtype=bool)
            area = np.count_nonzero(target)
            if not area:
                continue

            group = "Small" if area < 32**2 else "Medium" if area < 96**2 else "Large"
            valid_pixels = ~truth[region] | target
            base = base_pred[region] & valid_pixels
            extended = extended_pred[region] & valid_pixels
            base_covered = np.count_nonzero(base & target) / area >= 0.5
            extended_covered = np.count_nonzero(extended & target) / area >= 0.5
            groups[group].append((dice(base, target), dice(extended, target), base_covered, extended_covered))

    for name, items in groups.items():
        base, extended, base_covered, extended_covered = np.mean(items, axis=0)
        print(f"{name}: {len(items)} кратеров, Dice {base:.3f} → {extended:.3f}, покрыты хотя бы наполовину {base_covered:.1%} → {extended_covered:.1%}")


def main():
    torch.manual_seed(SEED)
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.RandomRotate90(p=0.75),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ], seed=SEED)

    valid_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

    train_ds = SegmentationDataset(TRAIN_DIR, train_transform, training=True)
    valid_ds = SegmentationDataset(VALID_DIR, valid_transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=1, shuffle=False, num_workers=0)

    model = smp.Unet(encoder_name="efficientnet-b1", encoder_weights="imagenet", classes=1).to(DEVICE)
    dice_loss = smp.losses.DiceLoss("binary", from_logits=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    @torch.inference_mode()
    def predict(images, original_size, extra_views=False):
        images = images.to(DEVICE)
        normal = model(images).sigmoid()
        mirrored = model(images.flip(-1)).sigmoid().flip(-1)

        def resize(probabilities):
            scaled = F.interpolate(probabilities, size=original_size, mode="bilinear", align_corners=False)
            return scaled[0, 0].cpu().numpy()

        base = resize((normal + mirrored) / 2)
        if not extra_views:
            return base, None

        vertical = model(images.flip(-2)).sigmoid().flip(-2)
        rotated = model(images.rot90(1, (-2, -1))).sigmoid().rot90(-1, (-2, -1))
        return base, resize((normal + mirrored + vertical + rotated) / 4)

    best_score = -1.0
    best_threshold = 0.5
    best_weights = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        progress = tqdm(train_loader, desc=f"Эпоха {epoch}/{EPOCHS}")
        for images, masks in progress:
            images = images.to(DEVICE)
            masks = masks.unsqueeze(1).float().to(DEVICE)
            logits = model(images)
            loss = F.binary_cross_entropy_with_logits(logits, masks) + dice_loss(logits, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            progress.set_postfix(loss=f"{loss.item():.4f}")
        scheduler.step()

        model.eval()
        scores = np.zeros(len(THRESHOLDS))
        for images, masks in valid_loader:
            truth = masks[0].numpy().astype(bool)
            probabilities, _ = predict(images, truth.shape)
            for i, threshold in enumerate(THRESHOLDS):
                scores[i] += dice(probabilities >= threshold, truth)

        scores /= len(valid_ds)
        index = int(np.argmax(scores))
        score, threshold = scores[index], THRESHOLDS[index]
        print(f"Dice на valid: {score:.4f}, порог: {threshold:.2f}", flush=True)

        if score > best_score:
            best_score, best_threshold = score, threshold
            best_weights = {name: value.detach().cpu().clone()
                            for name, value in model.state_dict().items()}

    model.load_state_dict(best_weights)
    model.eval()

    records = []
    for images, masks in tqdm(valid_loader, desc="Сравнение на valid"):
        truth = masks[0].numpy().astype(bool)
        base, extended = predict(images, truth.shape, extra_views=True)
        records.append((truth, base, extended))

    def extended_score(threshold):
        return np.mean([dice(extended >= threshold, truth) for truth, _, extended in records])

    base_score = np.mean([dice(base >= best_threshold, truth) for truth, base, _ in records])
    same_threshold_score = extended_score(best_threshold)
    coarse_threshold = max(THRESHOLDS, key=extended_score)
    center = round(100 * coarse_threshold)
    fine_thresholds = np.arange(center - 5, center + 6) / 100
    fine_threshold = max(fine_thresholds, key=extended_score)
    fine_score = extended_score(fine_threshold)

    comparison = [
        ("2 вида, исходный порог", best_threshold, base_score),
        ("4 вида, тот же порог", best_threshold, same_threshold_score),
        ("4 вида, шаг порога 0.05", coarse_threshold, extended_score(coarse_threshold)),
        ("4 вида, шаг порога 0.01", fine_threshold, fine_score),
    ]

    for name, threshold, score in comparison:
        print(f"{name}, порог {threshold:.2f}, Dice {score:.4f}")

    use_extra_views = fine_score > base_score
    final_threshold = fine_threshold if use_extra_views else best_threshold
    print(f"Для submission: {4 if use_extra_views else 2} вида, порог {final_threshold:.2f}")
    size_report(valid_ds, records, best_threshold, fine_threshold)

    test_folder = TEST_DIR / "images" if (TEST_DIR / "images").is_dir() else TEST_DIR
    rows = []
    for path in tqdm(image_paths(test_folder), desc="Тестовые снимки"):
        image = open_image(path)
        images = valid_transform(image=image)["image"].unsqueeze(0)
        base, extended = predict(images, image.shape[:2], extra_views=use_extra_views)
        probabilities = extended if use_extra_views else base
        rows.append((path.name, rle_encode(probabilities >= final_threshold)))

    with SUBMISSION.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("FILE_NAME", "TARGET"))
        writer.writerows(rows)

    print(f"Сохранено {len(rows)} строк в {SUBMISSION}")


if __name__ == "__main__":
    main()

