# датасет: https://github.com/sismetanin/rureviews
import csv
import random
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


DATASET_PATH = Path(__file__).with_name("women-clothing-accessories.3-class.balanced.csv")
CLASSES = ("negative", "neutral", "positive")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
RANDOM_SEED = 42
EPOCHS = 10
BATCH_SIZE = 64
MAX_WORDS = 96
VOCABULARY_SIZE = 20_000
PADDING_INDEX = 0
UNKNOWN_INDEX = 1
EMBEDDING_SIZE = 64
FILTER_COUNT = 64
LEARNING_RATE = 0.001
DROPOUT_PROBABILITY = 0.3


def load_reviews():
    reviews_by_class = {name: [] for name in CLASSES}
    seen_reviews = set()

    with DATASET_PATH.open(encoding="utf-8-sig", newline="") as dataset_file:
        rows = csv.DictReader(dataset_file, delimiter="\t")
        for row in rows:
            words = tuple(re.findall(r"\w+", row["review"].lower()))
            if not words or words in seen_reviews:
                continue
            seen_reviews.add(words)
            sentiment = row["sentiment"]
            if sentiment == "neautral":
                sentiment = "neutral"
            reviews_by_class[sentiment].append(words)

    random_generator = random.Random(RANDOM_SEED)
    train_reviews, validation_reviews, test_reviews = [], [], []

    for class_name, reviews in reviews_by_class.items():
        random_generator.shuffle(reviews)
        train_end = int(len(reviews) * 0.8)
        validation_end = int(len(reviews) * 0.9)
        label = CLASS_TO_INDEX[class_name]
        train_reviews.extend((words, label) for words in reviews[:train_end])
        validation_reviews.extend((words, label) for words in reviews[train_end:validation_end])
        test_reviews.extend((words, label) for words in reviews[validation_end:])

    return train_reviews, validation_reviews, test_reviews


def build_vocabulary(train_reviews):
    word_counts = Counter()
    for words, _ in train_reviews:
        word_counts.update(words[:MAX_WORDS])

    frequent_words = word_counts.most_common(VOCABULARY_SIZE - 2)
    return {word: index for index, (word, _) in enumerate(frequent_words, start=2)}


class ReviewDataset(Dataset):
    def __init__(self, reviews, vocabulary):
        self.reviews = reviews
        self.vocabulary = vocabulary

    def __len__(self):
        return len(self.reviews)

    def __getitem__(self, index):
        words, label = self.reviews[index]
        word_indices = [self.vocabulary.get(word, UNKNOWN_INDEX) for word in words[:MAX_WORDS]]
        word_indices.extend([PADDING_INDEX] * (MAX_WORDS - len(word_indices)))
        return torch.tensor(word_indices, dtype=torch.long), label

class ReviewClassifier(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, EMBEDDING_SIZE, padding_idx=PADDING_INDEX)
        self.convolution = nn.Conv1d(EMBEDDING_SIZE, FILTER_COUNT, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(DROPOUT_PROBABILITY)
        self.classifier = nn.Linear(FILTER_COUNT, len(CLASSES))

    def forward(self, word_indices):
        embeddings = self.embedding(word_indices)
        features = self.convolution(embeddings.transpose(1, 2)).relu()
        features = features.masked_fill(word_indices.unsqueeze(1) == PADDING_INDEX, 0)
        review_features = features.amax(dim=2)
        return self.classifier(self.dropout(review_features))


def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    num_classes = len(CLASSES)
    confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.long)
    
    with torch.no_grad():
        for word_indices, labels in data_loader:
            word_indices, labels = word_indices.to(device), labels.to(device)
            scores = model(word_indices)
            total_loss += criterion(scores, labels).item() * labels.size(0)
            predictions = scores.argmax(dim=1)
            for true_class, pred_class in zip(labels, predictions):
                confusion_matrix[true_class, pred_class] += 1

    accuracy = confusion_matrix.diag().sum().item() / len(data_loader.dataset)
    
    f1_scores = []
    for i in range(num_classes):
        tp = confusion_matrix[i, i].item() # Верно предсказали класс i
        fp = confusion_matrix[:, i].sum().item() - tp # Ошибочно приписали класс i другим
        fn = confusion_matrix[i, :].sum().item() - tp # Пропустили класс i
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        
    macro_f1 = sum(f1_scores) / num_classes
    avg_loss = total_loss / len(data_loader.dataset)
    return avg_loss, accuracy, macro_f1, confusion_matrix


def main():
    torch.manual_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_reviews, validation_reviews, test_reviews = load_reviews()
    vocabulary = build_vocabulary(train_reviews)
    train_dataset = ReviewDataset(train_reviews, vocabulary)
    validation_dataset = ReviewDataset(validation_reviews, vocabulary)
    test_dataset = ReviewDataset(test_reviews, vocabulary)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    model = ReviewClassifier(len(vocabulary) + 2).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1, threshold=0.0)
    best_validation_f1 = -1.0
    best_epoch = 0
    best_weights = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        progress = tqdm(train_loader, desc=f"Эпоха {epoch}/{EPOCHS}")
        for word_indices, labels in progress:
            word_indices, labels = word_indices.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(word_indices), labels)
            loss.backward()
            optimizer.step()

            batch_loss = loss.item()
            total_loss += batch_loss * labels.size(0)
            progress.set_postfix(loss=f"{batch_loss:.4f}")

        train_loss = total_loss / len(train_dataset)
        validation_loss, validation_accuracy, validation_f1, _ = evaluate(model, validation_loader, criterion, device)

        if validation_f1 > best_validation_f1:
            best_validation_f1 = validation_f1
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())

        print(f"Эпоха {epoch}/{EPOCHS} | train loss={train_loss:.4f} | val loss={validation_loss:.4f} | accuracy={validation_accuracy:.4f} | macro-F1={validation_f1:.4f} | lr={optimizer.param_groups[0]['lr']:.6g}")
        scheduler.step(validation_f1)

    model.load_state_dict(best_weights)
    print(f"Лучшая эпоха: {best_epoch} | val macro-F1={best_validation_f1:.4f}")
    test_loss, test_accuracy, test_f1, confusion_matrix = evaluate(model, test_loader, criterion, device)
    print(f"Тест | loss={test_loss:.4f} | accuracy={test_accuracy:.4f} | macro-F1={test_f1:.4f}")
    print("Матрица ошибок (строки: истинные классы, столбцы: предсказанные)")
    print(" " * 12 + " ".join(f"{name:>8}" for name in CLASSES))
    for class_name, row in zip(CLASSES, confusion_matrix.tolist()):
        print(f"{class_name:<12}" + " ".join(f"{count:>8}" for count in row))


if __name__ == "__main__":
    main()
