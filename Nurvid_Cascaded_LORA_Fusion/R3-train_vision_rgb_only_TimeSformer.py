import os
import json
from collections import Counter
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from Make_Dataset import NurViDDataset
from Model.R3_model_vision_only_TimeSformer import VideoOnlyTimeSformer as ActRecogTransformer
import config as cfg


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


def evaluate_rgb_model(model, data_loader, device, criterion, split_name):
    model.eval()
    split_loss, split_acc, split_cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for video_inputs, targets in data_loader:
            if video_inputs is None:
                continue
            video_inputs = video_inputs.to(device)
            targets = targets.to(device)
            predictions = model(video_inputs)
            loss = criterion(predictions, targets)
            if not torch.isfinite(loss):
                continue
            split_loss += loss.item() * len(targets)
            split_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
            split_cnt += len(targets)

    if split_cnt == 0:
        raise ValueError(f"No valid RGB {split_name} batches were produced. Check segment decoding and video integrity.")

    split_loss /= split_cnt
    split_acc = split_acc * 100.0 / split_cnt
    return split_loss, split_acc
# Experiment setup
exp = 'nurvid-exp-1-transformer-model_vision_only'
if not os.path.exists('exps/' + exp + '/'):
    os.makedirs('exps/' + exp + '/')
PATH = 'exps/' + exp + '/'
# Check CUDA availability
print("Using CUDA...")
use_cuda = torch.cuda.is_available()
device = torch.device("cuda:1" if use_cuda and torch.cuda.device_count() > 1 else ("cuda:0" if use_cuda else "cpu"))
torch.backends.cudnn.benchmark = True
# Parameters
params = {
    'batch_size': 8,
    'shuffle': True,
    'num_workers': 3
}
max_epochs = 250
# Load dataset annotations
ANNOTATIONS_FILE = cfg.file_paths['ANNOTATIONS_FILE']
VIDEO_DIR = cfg.file_paths['VIDEO_DIR']
# Load annotations from JSON
with open(ANNOTATIONS_FILE, 'r') as f:
    annotations = json.load(f)
# Keep only annotated RGB videos that exist on disk.
video_ids = [os.path.splitext(v)[0] for v in os.listdir(VIDEO_DIR) if v.endswith('.mp4')]
filtered_annotations = {}
for vid in video_ids:
    if vid not in annotations:
        continue
    video_path = os.path.join(VIDEO_DIR, f"{vid}.mp4")
    if os.path.exists(video_path):
        filtered_annotations[vid] = annotations[vid]

if len(filtered_annotations) < 2:
    raise ValueError(
        f"Need at least 2 annotated videos for train/val split, found {len(filtered_annotations)}. "
        f"Check ANNOTATIONS_FILE={ANNOTATIONS_FILE} and VIDEO_DIR={VIDEO_DIR}."
    )
# Split video IDs into benchmark-style train/val/test sets
train_ids, val_ids, test_ids = split_annotations_70_10_20(filtered_annotations)
# Create dictionaries for training, validation, and testing annotations
train_annotations = {vid: filtered_annotations[vid] for vid in train_ids}
val_annotations = {vid: filtered_annotations[vid] for vid in val_ids}
test_annotations = {vid: filtered_annotations[vid] for vid in test_ids}
# Define transformations for video and tokenizer for text
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
# Create datasets
training_set = NurViDDataset(
    annotations=train_annotations,
    video_dir=VIDEO_DIR,
    transform=transform,
    text_dir=None,
    tokenizer=None
)
validation_set = NurViDDataset(
    annotations=val_annotations,
    video_dir=VIDEO_DIR,
    transform=transform,
    text_dir=None,
    tokenizer=None
)
test_set = NurViDDataset(
    annotations=test_annotations,
    video_dir=VIDEO_DIR,
    transform=transform,
    text_dir=None,
    tokenizer=None
)
# def collate_fn(batch):
#     # Separate videos, texts, and targets
#     videos, texts, targets = zip(*batch)
#     # Stack video tensors
#     videos = torch.stack([v for v in videos if v is not None])
#     # Collate text inputs
#     text_keys = texts[0].keys()
#     texts_collated = {key: torch.cat([t[key] for t in texts if t is not None], dim=0) for key in text_keys}
#     # Stack targets
#     targets = torch.cat([t.unsqueeze(0) for t in targets], dim=0)
#     return videos, texts_collated, targets

def collate_fn(batch):
    # RGB-only training keeps segments with readable video only.
    batch = [(v, y) for v, _, y in batch if v is not None]
    
    if not batch:  # Handle empty batches
        return None, None
    
    videos, targets = zip(*batch)
    videos = torch.stack(videos)
    targets = torch.stack(targets)
    return videos, targets
# Data loaders
# training_generator = DataLoader(training_set, **params)
# validation_generator = DataLoader(validation_set, **params)
training_generator = DataLoader(training_set, batch_size=8, shuffle=True, num_workers=3, collate_fn=collate_fn)
validation_generator = DataLoader(validation_set, batch_size=8, shuffle=False, num_workers=3, collate_fn=collate_fn)
test_generator = DataLoader(test_set, batch_size=8, shuffle=False, num_workers=3, collate_fn=collate_fn)
print(f"Training samples: {len(training_set)}")
print(f"Validation samples: {len(validation_set)}")
print(f"Test samples: {len(test_set)}")
if len(training_set) == 0 or len(validation_set) == 0 or len(test_set) == 0:
    raise ValueError(
        f"Segment-level RGB dataset is empty after split. Train segments={len(training_set)}, "
        f"Val segments={len(validation_set)}, Test segments={len(test_set)}."
    )
# Initialize model
print("Initializing Model...")
video_pretrained_weights="/home/mereddd/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/Model/Pretrained_weights/TimeSformer_divST_32x32_224_HowTo100M.pyth"
model = ActRecogTransformer(pretrained_weights_path=video_pretrained_weights)
model = model.to(device)
# Training setup
lr = 1e-4
wt_decay = 5e-4
criterion = CrossEntropyLoss()
optimizer = SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wt_decay)
scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)
# Training loop
epoch_loss_train, epoch_loss_val = [], []
epoch_acc_train, epoch_acc_val = [], []
best_accuracy = 0.0
print("Begin Training...")
for epoch in range(max_epochs):
    # Training phase
    model.train()
    train_loss, train_acc, train_cnt = 0.0, 0.0, 0
    for video_inputs, targets in training_generator:
        if video_inputs is None:
            continue
        video_inputs = video_inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        predictions = model(video_inputs)
        loss = criterion(predictions, targets)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * len(targets)
        train_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
        train_cnt += len(targets)

    if train_cnt == 0:
        raise ValueError("No valid RGB training batches were produced. Check segment decoding and video integrity.")
    train_loss /= train_cnt
    train_acc = train_acc * 100.0 / train_cnt
    epoch_loss_train.append(train_loss)
    epoch_acc_train.append(train_acc)
    print(f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, Loss: {train_loss:.5f}")
    scheduler.step()
    # Validation phase
    val_loss, val_acc = evaluate_rgb_model(model, validation_generator, device, criterion, "validation")
    epoch_loss_val.append(val_loss)
    epoch_acc_val.append(val_acc)
    print(f"Epoch {epoch}: Val Acc: {val_acc:.2f}%, Loss: {val_loss:.5f}")
    # Save the best model
    if val_acc > best_accuracy:
        best_accuracy = val_acc
        torch.save(model.state_dict(), PATH + "best_model.pt")
        print(f"Saved Best Model at: {PATH}best_model.pt")
print(f"Training Complete! Best Validation Accuracy: {best_accuracy:.2f}%")

best_model_path = PATH + "best_model.pt"
if os.path.exists(best_model_path):
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_loss, test_acc = evaluate_rgb_model(model, test_generator, device, criterion, "test")
    print(f"Best Checkpoint Test Acc: {test_acc:.2f}%, Loss: {test_loss:.5f}")
# Visualization
def get_plot(path, train_metric, val_metric, title, train_label, val_label, xlabel, ylabel):
    plt.plot(train_metric, label=train_label)
    plt.plot(val_metric, label=val_label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.savefig(path + title + ".png")
    plt.close()
get_plot(PATH, epoch_acc_train, epoch_acc_val, 'Accuracy-' + exp, 'Train Accuracy', 'Validation Accuracy', 'Epochs', 'Accuracy')
get_plot(PATH, epoch_loss_train, epoch_loss_val, 'Loss-' + exp, 'Train Loss', 'Validation Loss', 'Epochs', 'Loss')
