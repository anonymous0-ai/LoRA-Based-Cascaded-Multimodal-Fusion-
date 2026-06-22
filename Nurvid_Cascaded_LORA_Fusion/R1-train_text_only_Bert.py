import json
import os
from collections import Counter

import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import train_test_split
from torch.nn import CrossEntropyLoss
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from transformers import BertTokenizer

from Make_Dataset import NurViDDataset
from Model.model_audio_only import TextOnlyBert as ActRecogTransformer
import config as cfg


exp = "nurvid-exp-1-text-only-bert"
if not os.path.exists("exps/" + exp + "/"):
    os.makedirs("exps/" + exp + "/")
PATH = "exps/" + exp + "/"

print("Using CUDA...")
use_cuda = torch.cuda.is_available()
device = torch.device("cuda:1" if use_cuda and torch.cuda.device_count() > 1 else ("cuda:0" if use_cuda else "cpu"))
torch.backends.cudnn.benchmark = True

params = {
    "batch_size": 8,
    "shuffle": True,
    "num_workers": 3,
}
max_epochs = 250

ANNOTATIONS_FILE = cfg.file_paths["ANNOTATIONS_FILE"]
TEXT_DIR = cfg.file_paths.get("TEXT_DIR")


def split_annotations_70_10_20(annotation_dict):
    video_ids = list(annotation_dict.keys())
    procedure_labels = [annotation_dict[vid].get("operationID") for vid in video_ids]
    label_counts = Counter(procedure_labels)
    stratify_labels = (
        procedure_labels
        if len(set(procedure_labels)) > 1 and min(label_counts.values()) >= 2
        else None
    )

    train_val_ids, test_ids = train_test_split(
        video_ids,
        test_size=0.2,
        random_state=42,
        stratify=stratify_labels,
    )

    train_val_stratify = None
    if stratify_labels is not None:
        train_val_label_map = {vid: annotation_dict[vid].get("operationID") for vid in train_val_ids}
        mapped_labels = [train_val_label_map[vid] for vid in train_val_ids]
        mapped_counts = Counter(mapped_labels)
        if len(set(mapped_labels)) > 1 and min(mapped_counts.values()) >= 2:
            train_val_stratify = mapped_labels

    train_ids, val_ids = train_test_split(
        train_val_ids,
        test_size=0.125,  # 12.5% of 80% -> 10% overall
        random_state=42,
        stratify=train_val_stratify,
    )
    return train_ids, val_ids, test_ids


def evaluate_text_model(model, data_loader, device, criterion, split_name):
    model.eval()
    split_loss, split_acc, split_cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for text_inputs, targets in data_loader:
            if text_inputs is None:
                continue

            text_inputs = {key: val.to(device) for key, val in text_inputs.items()}
            targets = targets.to(device)

            predictions = model(None, text_inputs)
            loss = criterion(predictions, targets)
            if not torch.isfinite(loss):
                continue
            split_loss += loss.item() * len(targets)
            split_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
            split_cnt += len(targets)

    if split_cnt == 0:
        raise ValueError(
            f"No valid {split_name} batches were produced. Check that segment transcript files exist in "
            f"TEXT_DIR={TEXT_DIR} and match the dataset naming convention."
        )

    split_loss /= split_cnt
    split_acc = split_acc * 100.0 / split_cnt
    return split_loss, split_acc

with open(ANNOTATIONS_FILE, "r") as f:
    annotations = json.load(f)

if len(annotations) < 2:
    raise ValueError(
        f"Need at least 2 annotated videos for train/val split, found {len(annotations)}. "
        f"Check ANNOTATIONS_FILE={ANNOTATIONS_FILE}."
    )

train_ids, val_ids, test_ids = split_annotations_70_10_20(annotations)
train_annotations = {vid: annotations[vid] for vid in train_ids}
val_annotations = {vid: annotations[vid] for vid in val_ids}
test_annotations = {vid: annotations[vid] for vid in test_ids}

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

training_set = NurViDDataset(
    annotations=train_annotations,
    video_dir=None,
    text_dir=TEXT_DIR,
    transform=None,
    tokenizer=tokenizer,
)
validation_set = NurViDDataset(
    annotations=val_annotations,
    video_dir=None,
    text_dir=TEXT_DIR,
    transform=None,
    tokenizer=tokenizer,
)
test_set = NurViDDataset(
    annotations=test_annotations,
    video_dir=None,
    text_dir=TEXT_DIR,
    transform=None,
    tokenizer=tokenizer,
)


def collate_fn(batch):
    batch = [(text, target) for _, text, target in batch if text is not None]
    if not batch:
        return None, None

    texts, targets = zip(*batch)
    text_keys = texts[0].keys()
    texts_collated = {key: torch.cat([t[key] for t in texts], dim=0) for key in text_keys}
    targets = torch.stack(targets)
    return texts_collated, targets


training_generator = DataLoader(training_set, batch_size=8, shuffle=True, num_workers=3, collate_fn=collate_fn)
validation_generator = DataLoader(validation_set, batch_size=8, shuffle=False, num_workers=3, collate_fn=collate_fn)
test_generator = DataLoader(test_set, batch_size=8, shuffle=False, num_workers=3, collate_fn=collate_fn)

print(f"Training samples: {len(training_set)}")
print(f"Validation samples: {len(validation_set)}")
print(f"Test samples: {len(test_set)}")
if len(training_set) == 0 or len(validation_set) == 0 or len(test_set) == 0:
    raise ValueError(
        f"Segment-level text dataset is empty after split. Train segments={len(training_set)}, "
        f"Val segments={len(validation_set)}, Test segments={len(test_set)}."
    )

print("Initializing Model...")
model = ActRecogTransformer(pretrained_model_name="bert-base-uncased", num_classes=177)
model = model.to(device)

lr = 1e-4
wt_decay = 5e-4
criterion = CrossEntropyLoss()
optimizer = SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wt_decay)
scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)

epoch_loss_train, epoch_loss_val = [], []
epoch_acc_train, epoch_acc_val = [], []
best_accuracy = 0.0

print("Begin Training...")
for epoch in range(max_epochs):
    model.train()
    train_loss, train_acc, train_cnt = 0.0, 0.0, 0

    for text_inputs, targets in training_generator:
        if text_inputs is None:
            continue

        text_inputs = {key: val.to(device) for key, val in text_inputs.items()}
        targets = targets.to(device)

        optimizer.zero_grad()
        predictions = model(None, text_inputs)
        loss = criterion(predictions, targets)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * len(targets)
        train_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
        train_cnt += len(targets)

    if train_cnt == 0:
        raise ValueError(
            "No valid text training batches were produced. Check that segment transcript files exist in "
            f"TEXT_DIR={TEXT_DIR} and match the dataset naming convention."
        )

    train_loss /= train_cnt
    train_acc = train_acc * 100.0 / train_cnt
    epoch_loss_train.append(train_loss)
    epoch_acc_train.append(train_acc)
    print(f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, Loss: {train_loss:.5f}")
    scheduler.step()

    val_loss, val_acc = evaluate_text_model(model, validation_generator, device, criterion, "validation")
    epoch_loss_val.append(val_loss)
    epoch_acc_val.append(val_acc)
    print(f"Epoch {epoch}: Val Acc: {val_acc:.2f}%, Loss: {val_loss:.5f}")

    if val_acc > best_accuracy:
        best_accuracy = val_acc
        torch.save(model.state_dict(), PATH + "best_model.pt")
        print(f"Saved Best Model at: {PATH}best_model.pt")

print(f"Training Complete! Best Validation Accuracy: {best_accuracy:.2f}%")

best_model_path = PATH + "best_model.pt"
if os.path.exists(best_model_path):
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_loss, test_acc = evaluate_text_model(model, test_generator, device, criterion, "test")
    print(f"Best Checkpoint Test Acc: {test_acc:.2f}%, Loss: {test_loss:.5f}")


def get_plot(path, train_metric, val_metric, title, train_label, val_label, xlabel, ylabel):
    plt.plot(train_metric, label=train_label)
    plt.plot(val_metric, label=val_label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.savefig(path + title + ".png")
    plt.close()


get_plot(PATH, epoch_acc_train, epoch_acc_val, "Accuracy-" + exp, "Train Accuracy", "Validation Accuracy", "Epochs", "Accuracy")
get_plot(PATH, epoch_loss_train, epoch_loss_val, "Loss-" + exp, "Train Loss", "Validation Loss", "Epochs", "Loss")
