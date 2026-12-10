import csv
import json
import shutil
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.data.converter import merge_multi_segment


BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "train"
TRAIN_ANNOTATIONS = BASE_DIR / "train.json"
TEST_DIR = BASE_DIR / "test_score"
SUBMISSION_PATH = BASE_DIR / "submission.csv"
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png"}

MODEL_NAME = "yolov8n-seg.pt"
CLASS_ID = 0
EPOCHS = 15
BATCH_SIZE = 4
IMAGE_SIZE = 640
VALIDATION_FRACTION = 0.15
SEED = 42
CONFIDENCE_THRESHOLD = 0.05
MAX_DETECTIONS = 1000
MAX_SUBMISSION_OBJECTS = 300
EXAMPLE_COUNT = 2


def build_dataset(dataset_dir):
    with TRAIN_ANNOTATIONS.open(encoding="utf-8") as file:
        annotations = json.load(file)

    objects_by_image = defaultdict(list)
    for annotation in annotations["annotations"]:
        polygons = [polygon for polygon in annotation["segmentation"] if len(polygon) >= 6 and len(polygon) % 2 == 0]
        if not polygons:
            continue

        if len(polygons) > 1:
            points = np.concatenate(merge_multi_segment(polygons), axis=0)
        else:
            points = np.asarray(polygons[0]).reshape(-1, 2)
        objects_by_image[annotation["image_id"]].append(points)

    images = annotations["images"]
    Random(SEED).shuffle(images)
    validation_count = max(1, round(len(images) * VALIDATION_FRACTION))
    splits = {"train": images[validation_count:], "val": images[:validation_count]}

    for split_name, split_images in splits.items():
        images_dir = dataset_dir / "images" / split_name
        labels_dir = dataset_dir / "labels" / split_name
        images_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)

        for image in split_images:
            image_name = Path(image["file_name"]).name
            shutil.copyfile(TRAIN_DIR / image["file_name"], images_dir / image_name)

            label_path = labels_dir / Path(image_name).with_suffix(".txt")
            with label_path.open("w", encoding="utf-8") as file:
                for points in objects_by_image[image["id"]]:
                    normalized = (points / [image["width"], image["height"]]).clip(0, 1)
                    coordinates = " ".join(f"{value:.6f}" for value in normalized.flat)
                    file.write(f"{CLASS_ID} {coordinates}\n")

    config = {"path": dataset_dir.as_posix(), "train": "images/train", "val": "images/val", "names": {CLASS_ID: "stone"}}
    config_path = dataset_dir / "dataset.yaml"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def save_submission(model, test_count, device):
    results = model.predict(
        source=str(TEST_DIR),
        stream=True,
        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        iou=0.6,
        max_det=MAX_DETECTIONS,
        retina_masks=True,
        device=device,
        verbose=False,
    )

    examples_saved = 0
    with SUBMISSION_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["FILE_NAME", "CONFIDENCE", "TARGET"])

        for result in tqdm(results, total=test_count, desc="Тест"):
            if result.masks is None:
                continue

            image_name = Path(result.path).name
            predictions = sorted(zip(result.boxes.conf.tolist(), result.masks.xyn), key=lambda prediction: round(prediction[0], 6), reverse=True)
            objects_saved = 0
            for confidence, polygon in predictions:
                polygon = polygon.clip(0, 1).round(6)
                points = [point for point, _ in groupby(map(tuple, polygon.tolist()))]
                if len(points) > 1 and points[0] == points[-1]:
                    points.pop()
                if len(set(points)) < 3:
                    continue

                double_area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]))
                if abs(double_area) < 1e-12:
                    continue

                coordinates = " ".join(f"{x:.6f} {y:.6f}" for x, y in points)
                writer.writerow([image_name, float(f"{confidence:.6f}"), f"{CLASS_ID} {coordinates}"])
                objects_saved += 1
                if objects_saved == MAX_SUBMISSION_OBJECTS:
                    break

            if objects_saved and examples_saved < EXAMPLE_COUNT:
                example = result.plot(boxes=False, labels=False, pil=True)
                examples_saved += 1
                example.save(BASE_DIR / f"segmentation_example_{examples_saved}.png")


def main():
    test_images = sorted(path for path in TEST_DIR.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not test_images:
        raise FileNotFoundError(f"В папке {TEST_DIR} нет тестовых изображений")

    device = 0 if torch.cuda.is_available() else "cpu"
    with TemporaryDirectory(prefix="dl_lab3_") as temporary_dir:
        work_dir = Path(temporary_dir)
        dataset_config = build_dataset(work_dir / "dataset")
        model = YOLO(MODEL_NAME)

        with tqdm(total=EPOCHS, desc="Обучение", unit="эпоха") as progress:
            def show_epoch_metrics(trainer):
                epoch = trainer.epoch + 1
                if epoch <= progress.n:
                    return

                metrics = trainer.metrics
                progress.set_postfix(mAP50=f"{metrics['metrics/mAP50(M)']:.4f}", mAP50_95=f"{metrics['metrics/mAP50-95(M)']:.4f}", refresh=False)
                progress.update(epoch - progress.n)

            model.add_callback("on_fit_epoch_end", show_epoch_metrics)
            model.train(
                data=str(dataset_config),
                epochs=EPOCHS,
                batch=BATCH_SIZE,
                imgsz=IMAGE_SIZE,
                device=device,
                seed=SEED,
                workers=0,
                max_det=MAX_DETECTIONS,
                project=str(work_dir / "runs"),
                name="train",
                plots=False,
            )

        best_model = YOLO(str(model.trainer.best))
        save_submission(best_model, len(test_images), device)


if __name__ == "__main__":
    main()
