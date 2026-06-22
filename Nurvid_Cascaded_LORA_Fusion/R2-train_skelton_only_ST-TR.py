import json
import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from Model.R2_model_skeleton_only_ST_TR import SkeletonOnlySTTR as ActRecogTransformer
import config as cfg


BODY_KEYPOINT_INDICES = list(range(23))
# Keep a compact but broader face subset around eyes, nose, and mouth.
FACE_KEYPOINT_INDICES = [23, 30, 37, 45, 53, 59, 68, 71, 77]
# COCO-WholeBody left hand starts at 91, right hand at 112.
# Keep wrist-adjacent, palm, and fingertip-chain landmarks for hand articulation.
LEFT_HAND_KEYPOINT_INDICES = [91, 92, 94, 95, 96, 98, 99, 100, 102, 103, 104, 106, 107, 108, 111]
RIGHT_HAND_KEYPOINT_INDICES = [112, 113, 115, 116, 117, 119, 120, 121, 123, 124, 125, 127, 128, 129, 132]
SELECTED_KEYPOINT_INDICES = (
    BODY_KEYPOINT_INDICES
    + FACE_KEYPOINT_INDICES
    + LEFT_HAND_KEYPOINT_INDICES
    + RIGHT_HAND_KEYPOINT_INDICES
)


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
        test_size=0.125,
        random_state=42,
        stratify=train_val_stratify,
    )
    return train_ids, val_ids, test_ids


def format_segment_id(video_id, start_time, end_time):
    return f"{video_id}_{start_time:.2f}_{end_time:.2f}".replace(".", "p")


class NurViDSkeletonDataset(Dataset):
    def __init__(self, annotations, skeleton_dir, max_persons=4, selected_keypoints=None):
        self.skeleton_dir = skeleton_dir
        self.max_persons = max_persons
        self.selected_keypoints = selected_keypoints
        self.samples = []
        for video_id, video_info in annotations.items():
            for ann in video_info.get("annotations", []):
                segment = ann.get("segment")
                action_id = ann.get("actionID")
                if not segment or len(segment) != 2 or action_id is None:
                    continue
                segment_id = format_segment_id(video_id, float(segment[0]), float(segment[1]))
                skeleton_path = os.path.join(skeleton_dir, f"{segment_id}.npz")
                if os.path.exists(skeleton_path):
                    self.samples.append(
                        {
                            "video_id": video_id,
                            "segment_id": segment_id,
                            "path": skeleton_path,
                            "action_id": int(action_id) - 1,
                        }
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        with np.load(sample["path"]) as data:
            keypoints = np.array(data["keypoints"], dtype=np.float32, copy=True)

        if self.selected_keypoints is not None:
            keypoints = keypoints[:, :, self.selected_keypoints, :]

        keypoints[..., :2] /= 224.0
        num_frames, num_persons, num_keypoints, num_channels = keypoints.shape
        padded = np.zeros((num_frames, self.max_persons, num_keypoints, num_channels), dtype=np.float32)
        keep_persons = min(num_persons, self.max_persons)
        padded[:, :keep_persons] = keypoints[:, :keep_persons]

        skeleton_tensor = torch.from_numpy(padded).clone()
        target = torch.tensor(sample["action_id"], dtype=torch.long)
        return skeleton_tensor, target


def evaluate_skeleton_model(model, data_loader, device, criterion, split_name):
    model.eval()
    split_loss, split_acc, split_cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for skeleton_inputs, targets in data_loader:
            skeleton_inputs = skeleton_inputs.to(device)
            targets = targets.to(device)

            predictions = model(skeleton_inputs)
            loss = criterion(predictions, targets)
            if not torch.isfinite(loss):
                continue

            split_loss += loss.item() * len(targets)
            split_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
            split_cnt += len(targets)

    if split_cnt == 0:
        raise ValueError(
            f"No valid skeleton {split_name} batches were produced. Check extracted skeleton npz files."
        )

    split_loss /= split_cnt
    split_acc = split_acc * 100.0 / split_cnt
    return split_loss, split_acc


exp = "nurvid-exp-1-skeleton-only-sttr"
if not os.path.exists("exps/" + exp + "/"):
    os.makedirs("exps/" + exp + "/")
PATH = "exps/" + exp + "/"

print("Using CUDA...")
use_cuda = torch.cuda.is_available()
device = torch.device("cuda:1" if use_cuda and torch.cuda.device_count() > 1 else ("cuda:0" if use_cuda else "cpu"))
torch.backends.cudnn.benchmark = True

params = {
    "batch_size": 2,
    "shuffle": True,
    "num_workers": 3,
}
max_epochs = 150

ANNOTATIONS_FILE = cfg.file_paths["ANNOTATIONS_FILE"]
SKELETON_DIR = cfg.file_paths.get("SKELETON_DIR", "/home/mereddd/Nurvid_fusion_work/data/segment_skeletons")
STTR_PRETRAINED_WEIGHTS = cfg.file_paths.get("STTR_PRETRAINED_WEIGHTS")
MAX_PERSONS = 4

with open(ANNOTATIONS_FILE, "r") as f:
    annotations = json.load(f)

if len(annotations) < 2:
    raise ValueError(
        f"Need at least 2 annotated videos for train/val/test split, found {len(annotations)}. "
        f"Check ANNOTATIONS_FILE={ANNOTATIONS_FILE}."
    )

train_ids, val_ids, test_ids = split_annotations_70_10_20(annotations)
train_annotations = {vid: annotations[vid] for vid in train_ids}
val_annotations = {vid: annotations[vid] for vid in val_ids}
test_annotations = {vid: annotations[vid] for vid in test_ids}

training_set = NurViDSkeletonDataset(
    train_annotations,
    SKELETON_DIR,
    max_persons=MAX_PERSONS,
    selected_keypoints=SELECTED_KEYPOINT_INDICES,
)
validation_set = NurViDSkeletonDataset(
    val_annotations,
    SKELETON_DIR,
    max_persons=MAX_PERSONS,
    selected_keypoints=SELECTED_KEYPOINT_INDICES,
)
test_set = NurViDSkeletonDataset(
    test_annotations,
    SKELETON_DIR,
    max_persons=MAX_PERSONS,
    selected_keypoints=SELECTED_KEYPOINT_INDICES,
)

training_generator = DataLoader(training_set, batch_size=8, shuffle=True, num_workers=3)
validation_generator = DataLoader(validation_set, batch_size=8, shuffle=False, num_workers=3)
test_generator = DataLoader(test_set, batch_size=8, shuffle=False, num_workers=3)

print(f"Training samples: {len(training_set)}")
print(f"Validation samples: {len(validation_set)}")
print(f"Test samples: {len(test_set)}")
print(f"Selected skeleton keypoints: {len(SELECTED_KEYPOINT_INDICES)}")
if len(training_set) == 0 or len(validation_set) == 0 or len(test_set) == 0:
    raise ValueError(
        f"Segment-level skeleton dataset is empty after split. Train segments={len(training_set)}, "
        f"Val segments={len(validation_set)}, Test segments={len(test_set)}. "
        f"Check SKELETON_DIR={SKELETON_DIR}."
    )

sample_skeleton, _ = training_set[0]
num_frames, num_persons, num_keypoints, in_chans = sample_skeleton.shape

print("Initializing Model...")
model = ActRecogTransformer(
    num_frames=num_frames,
    num_persons=num_persons,
    num_keypoints=num_keypoints,
    in_chans=in_chans,
    num_classes=177,
    pretrained_weights_path=STTR_PRETRAINED_WEIGHTS,
)
model = model.to(device)

lr = 1e-4
wt_decay = 1e-4
criterion = CrossEntropyLoss()
optimizer = AdamW(model.parameters(), lr=lr, weight_decay=wt_decay)
scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)

epoch_loss_train, epoch_loss_val = [], []
epoch_acc_train, epoch_acc_val = [], []
best_accuracy = 0.0

print("Begin Training...")
for epoch in range(max_epochs):
    model.train()
    train_loss, train_acc, train_cnt = 0.0, 0.0, 0

    for skeleton_inputs, targets in training_generator:
        skeleton_inputs = skeleton_inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        predictions = model(skeleton_inputs)
        loss = criterion(predictions, targets)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * len(targets)
        train_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
        train_cnt += len(targets)

    if train_cnt == 0:
        raise ValueError("No valid skeleton training batches were produced. Check extracted segment skeleton files.")

    train_loss /= train_cnt
    train_acc = train_acc * 100.0 / train_cnt
    epoch_loss_train.append(train_loss)
    epoch_acc_train.append(train_acc)
    print(f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, Loss: {train_loss:.5f}")
    scheduler.step()

    val_loss, val_acc = evaluate_skeleton_model(model, validation_generator, device, criterion, "validation")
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
    test_loss, test_acc = evaluate_skeleton_model(model, test_generator, device, criterion, "test")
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
