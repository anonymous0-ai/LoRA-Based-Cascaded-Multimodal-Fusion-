import json
import os
from collections import Counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import BertTokenizer

from Model.R2_model_skeleton_only_ST_TR import SkeletonOnlySTTR
from Model.R3_model_vision_only_TimeSformer import VideoOnlyTimeSformer
from Model.model_audio_only import TextOnlyBert
import config as cfg


BODY_KEYPOINT_INDICES = list(range(23))
FACE_KEYPOINT_INDICES = [23, 30, 37, 45, 53, 59, 68, 71, 77]
LEFT_HAND_KEYPOINT_INDICES = [91, 92, 94, 95, 96, 98, 99, 100, 102, 103, 104, 106, 107, 108, 111]
RIGHT_HAND_KEYPOINT_INDICES = [112, 113, 115, 116, 117, 119, 120, 121, 123, 124, 125, 127, 128, 129, 132]
SELECTED_KEYPOINT_INDICES = (
    BODY_KEYPOINT_INDICES
    + FACE_KEYPOINT_INDICES
    + LEFT_HAND_KEYPOINT_INDICES
    + RIGHT_HAND_KEYPOINT_INDICES
)


def load_text_checkpoint(model, checkpoint_path):
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if any(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {
            (key[7:] if key.startswith("module.") else key): value
            for key, value in state_dict.items()
        }
    state_dict.pop("base_model.embeddings.position_ids", None)
    model.load_state_dict(state_dict, strict=True)


def load_checkpoint_cleanly(model, checkpoint_path, model_name):
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if any(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {
            (key[7:] if key.startswith("module.") else key): value
            for key, value in state_dict.items()
        }
    model.load_state_dict(state_dict, strict=True)


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base_layer = base_layer
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_down = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, base_layer.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=np.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x):
        return self.base_layer(x) + self.lora_up(self.dropout(self.lora_down(x))) * self.scale


class LoRAConv2d(nn.Module):
    def __init__(self, base_layer, rank=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base_layer = base_layer
        self.scale = alpha / rank
        self.dropout = nn.Dropout2d(dropout)
        self.lora_down = nn.Conv2d(base_layer.in_channels, rank, kernel_size=1, stride=base_layer.stride, padding=0, bias=False)
        self.lora_up = nn.Conv2d(rank, base_layer.out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=np.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x):
        return self.base_layer(x) + self.lora_up(self.dropout(self.lora_down(x))) * self.scale


class LoRAConv1d(nn.Module):
    def __init__(self, base_layer, rank=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base_layer = base_layer
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_down = nn.Conv1d(base_layer.in_channels, rank, kernel_size=1, stride=base_layer.stride, padding=0, bias=False)
        self.lora_up = nn.Conv1d(rank, base_layer.out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=np.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x):
        return self.base_layer(x) + self.lora_up(self.dropout(self.lora_down(x))) * self.scale


def freeze_module(module):
    for param in module.parameters():
        param.requires_grad = False


def apply_lora(module, linear_rank=8, conv_rank=8, alpha=16, dropout=0.0):
    for name, child in list(module.named_children()):
        if isinstance(child, (LoRALinear, LoRAConv2d, LoRAConv1d)):
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=linear_rank, alpha=alpha, dropout=dropout))
        elif isinstance(child, nn.Conv2d):
            setattr(module, name, LoRAConv2d(child, rank=conv_rank, alpha=alpha, dropout=dropout))
        elif isinstance(child, nn.Conv1d):
            setattr(module, name, LoRAConv1d(child, rank=conv_rank, alpha=alpha, dropout=dropout))
        else:
            apply_lora(child, linear_rank=linear_rank, conv_rank=conv_rank, alpha=alpha, dropout=dropout)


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


class NurViDRGBSkeletonTextDataset(Dataset):
    def __init__(
        self,
        annotations,
        video_dir,
        skeleton_dir,
        text_dir,
        tokenizer,
        transform,
        video_num_frames=8,
        skeleton_max_persons=4,
        selected_keypoints=None,
        frame_size=(224, 224),
    ):
        self.annotations = annotations
        self.video_dir = video_dir
        self.skeleton_dir = skeleton_dir
        self.text_dir = text_dir
        self.tokenizer = tokenizer
        self.transform = transform
        self.video_num_frames = video_num_frames
        self.skeleton_max_persons = skeleton_max_persons
        self.selected_keypoints = selected_keypoints
        self.frame_size = frame_size
        self.samples = self._build_samples()

    def _build_samples(self):
        samples = []
        for video_id, video_info in self.annotations.items():
            video_path = os.path.join(self.video_dir, f"{video_id}.mp4")
            if not os.path.exists(video_path):
                continue
            for annotation in video_info.get("annotations", []):
                segment = annotation.get("segment")
                action_id = annotation.get("actionID")
                if not segment or len(segment) != 2 or action_id is None:
                    continue
                start_time, end_time = float(segment[0]), float(segment[1])
                segment_id = format_segment_id(video_id, start_time, end_time)
                skeleton_path = os.path.join(self.skeleton_dir, f"{segment_id}.npz")
                text_path = os.path.join(self.text_dir, f"{segment_id}.txt")
                if not os.path.exists(skeleton_path) or not os.path.exists(text_path):
                    continue
                samples.append(
                    {
                        "video_path": video_path,
                        "skeleton_path": skeleton_path,
                        "text_path": text_path,
                        "start_time": start_time,
                        "end_time": end_time,
                        "action_id": int(action_id) - 1,
                    }
                )
        return samples

    def __len__(self):
        return len(self.samples)

    def _load_video_segment(self, video_path, start_time, end_time):
        frames = []
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not fps or fps <= 0 or total_frames <= 0:
            cap.release()
            return None

        start_frame = max(0, int(start_time * fps))
        end_frame = min(total_frames - 1, int(end_time * fps))
        if end_frame < start_frame:
            cap.release()
            return None

        if end_frame == start_frame:
            frame_indices = [start_frame] * self.video_num_frames
        else:
            frame_indices = [
                int(start_frame + (end_frame - start_frame) * idx / max(self.video_num_frames - 1, 1))
                for idx in range(self.video_num_frames)
            ]

        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame = cv2.resize(frame, self.frame_size)
            frame = self.transform(frame) if self.transform else torch.from_numpy(frame)
            frames.append(frame)

        cap.release()
        if len(frames) < self.video_num_frames and frames:
            frames.extend([frames[-1]] * (self.video_num_frames - len(frames)))
        return torch.stack(frames) if frames else None

    def _load_skeleton(self, skeleton_path):
        with np.load(skeleton_path) as data:
            keypoints = np.array(data["keypoints"], dtype=np.float32, copy=True)
        if self.selected_keypoints is not None:
            keypoints = keypoints[:, :, self.selected_keypoints, :]
        keypoints[..., :2] /= 224.0
        num_frames, num_persons, num_keypoints, num_channels = keypoints.shape
        padded = np.zeros((num_frames, self.skeleton_max_persons, num_keypoints, num_channels), dtype=np.float32)
        keep_persons = min(num_persons, self.skeleton_max_persons)
        padded[:, :keep_persons] = keypoints[:, :keep_persons]
        return torch.from_numpy(padded).clone()

    def _load_text(self, text_path):
        try:
            with open(text_path, "r") as f:
                text = f.read().strip()
        except Exception:
            return None
        return self.tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=128,
        )

    def __getitem__(self, idx):
        sample = self.samples[idx]
        video = self._load_video_segment(sample["video_path"], sample["start_time"], sample["end_time"])
        if video is None:
            return None, None, None, None
        skeleton = self._load_skeleton(sample["skeleton_path"])
        text = self._load_text(sample["text_path"])
        if text is None:
            return None, None, None, None
        return video, skeleton, text, torch.tensor(sample["action_id"], dtype=torch.long)


def collate_fn(batch):
    batch = [(v, s, t, y) for v, s, t, y in batch if v is not None and s is not None and t is not None]
    if not batch:
        return None, None, None, None
    videos, skeletons, texts, targets = zip(*batch)
    text_keys = texts[0].keys()
    texts_collated = {key: torch.cat([t[key] for t in texts], dim=0) for key in text_keys}
    return torch.stack(videos), torch.stack(skeletons), texts_collated, torch.stack(targets)


class RGBSkeletonLoRAFusion(nn.Module):
    def __init__(
        self,
        skeleton_ckpt_path,
        vision_ckpt_path,
        skeleton_shape,
        num_classes=177,
        vision_num_frames=8,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.15,
    ):
        super().__init__()
        num_skeleton_frames, num_persons, num_keypoints, in_chans = skeleton_shape

        self.skeleton_model = SkeletonOnlySTTR(
            num_frames=num_skeleton_frames,
            num_persons=num_persons,
            num_keypoints=num_keypoints,
            in_chans=in_chans,
            num_classes=num_classes,
            pretrained_weights_path=None,
        )
        self.vision_model = VideoOnlyTimeSformer(
            num_frames=vision_num_frames,
            pretrained_weights_path=None,
            num_classes=num_classes,
        )

        self.skeleton_model.load_state_dict(torch.load(skeleton_ckpt_path, map_location="cpu"))
        self.vision_model.load_state_dict(torch.load(vision_ckpt_path, map_location="cpu"))

        freeze_module(self.skeleton_model)
        freeze_module(self.vision_model)

        apply_lora(self.skeleton_model.base_model, linear_rank=lora_rank, conv_rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
        apply_lora(self.vision_model.base_model, linear_rank=lora_rank, conv_rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)

        fusion_dim = self.skeleton_model.feature_dim + self.vision_model.feature_dim
        self.feature_dim = fusion_dim
        self.branch_feature_dim = 512
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 512),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

    def forward_features(self, video_inputs, skeleton_inputs):
        vision_features = self.vision_model.forward_features(video_inputs)
        skeleton_features = self.skeleton_model.forward_features(skeleton_inputs)
        return torch.cat([vision_features, skeleton_features], dim=1)

    def forward_branch_features(self, video_inputs, skeleton_inputs):
        fused_features = self.forward_features(video_inputs, skeleton_inputs)
        return self.fusion_head[:-1](fused_features)

    def forward(self, video_inputs, skeleton_inputs):
        branch_features = self.forward_branch_features(video_inputs, skeleton_inputs)
        return self.fusion_head[-1](branch_features)


class RGBSkeletonTextLoRAFusion(nn.Module):
    def __init__(
        self,
        rgbskeleton_fusion_ckpt_path,
        text_ckpt_path,
        skeleton_shape,
        num_classes=177,
        vision_num_frames=8,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.15,
    ):
        super().__init__()
        self.rgbskeleton_model = RGBSkeletonLoRAFusion(
            skeleton_ckpt_path="exps/nurvid-exp-1-skeleton-only-sttr/best_model.pt",
            vision_ckpt_path="exps/nurvid-exp-1-transformer-model_vision_only/best_model.pt",
            skeleton_shape=skeleton_shape,
            num_classes=num_classes,
            vision_num_frames=vision_num_frames,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        self.text_model = TextOnlyBert(pretrained_model_name="bert-base-uncased", num_classes=num_classes)

        load_checkpoint_cleanly(self.rgbskeleton_model, rgbskeleton_fusion_ckpt_path, "RGB+skeleton fusion")
        load_text_checkpoint(self.text_model, text_ckpt_path)

        freeze_module(self.rgbskeleton_model)
        freeze_module(self.text_model)

        apply_lora(self.rgbskeleton_model, linear_rank=lora_rank, conv_rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
        apply_lora(self.text_model.base_model, linear_rank=lora_rank, conv_rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)

        fusion_dim = self.rgbskeleton_model.branch_feature_dim + self.text_model.feature_dim
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 768),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(768, num_classes),
        )

    def forward(self, video_inputs, skeleton_inputs, text_inputs):
        rgbskeleton_features = self.rgbskeleton_model.forward_branch_features(video_inputs, skeleton_inputs)
        text_features = self.text_model.forward_features(text_inputs)
        fused_features = torch.cat([rgbskeleton_features, text_features], dim=1)
        return self.fusion_head(fused_features)


def evaluate_model(model, data_loader, device, criterion, split_name):
    model.eval()
    split_loss, split_acc, split_cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for video_inputs, skeleton_inputs, text_inputs, targets in data_loader:
            if video_inputs is None:
                continue
            video_inputs = video_inputs.to(device)
            skeleton_inputs = skeleton_inputs.to(device)
            text_inputs = {key: val.to(device) for key, val in text_inputs.items()}
            targets = targets.to(device)
            predictions = model(video_inputs, skeleton_inputs, text_inputs)
            loss = criterion(predictions, targets)
            if not torch.isfinite(loss):
                continue
            split_loss += loss.item() * len(targets)
            split_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
            split_cnt += len(targets)
    if split_cnt == 0:
        raise ValueError(f"No valid {split_name} batches were produced for RGB+skeleton+text fusion.")
    return split_loss / split_cnt, split_acc * 100.0 / split_cnt


def get_plot(path, train_metric, val_metric, title, train_label, val_label, xlabel, ylabel):
    plt.plot(train_metric, label=train_label)
    plt.plot(val_metric, label=val_label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.savefig(path + title + ".png")
    plt.close()


exp = "nurvid-exp-r1-r2-r3-lora-fusion"
if not os.path.exists("exps/" + exp + "/"):
    os.makedirs("exps/" + exp + "/")
PATH = "exps/" + exp + "/"

print("Using CUDA...")
use_cuda = torch.cuda.is_available()
device = torch.device("cuda:1" if use_cuda and torch.cuda.device_count() > 1 else ("cuda:0" if use_cuda else "cpu"))
torch.backends.cudnn.benchmark = True

max_epochs = 100
batch_size = 2

ANNOTATIONS_FILE = cfg.file_paths["ANNOTATIONS_FILE"]
VIDEO_DIR = cfg.file_paths["VIDEO_DIR"]
SKELETON_DIR = cfg.file_paths["SKELETON_DIR"]
TEXT_DIR = cfg.file_paths["TEXT_DIR"]
RGBSKELETON_FUSION_CKPT = "exps/nurvid-exp-r2-r3-lora-fusion/best_model.pt"
TEXT_CKPT = "exps/nurvid-exp-1-text-only-bert/best_model.pt"

with open(ANNOTATIONS_FILE, "r") as f:
    annotations = json.load(f)

if len(annotations) < 2:
    raise ValueError(f"Need at least 2 annotated videos for train/val/test split, found {len(annotations)}.")

train_ids, val_ids, test_ids = split_annotations_70_10_20(annotations)
train_annotations = {vid: annotations[vid] for vid in train_ids}
val_annotations = {vid: annotations[vid] for vid in val_ids}
test_annotations = {vid: annotations[vid] for vid in test_ids}

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

training_set = NurViDRGBSkeletonTextDataset(
    train_annotations,
    video_dir=VIDEO_DIR,
    skeleton_dir=SKELETON_DIR,
    text_dir=TEXT_DIR,
    tokenizer=tokenizer,
    transform=transform,
    video_num_frames=8,
    skeleton_max_persons=4,
    selected_keypoints=SELECTED_KEYPOINT_INDICES,
)
validation_set = NurViDRGBSkeletonTextDataset(
    val_annotations,
    video_dir=VIDEO_DIR,
    skeleton_dir=SKELETON_DIR,
    text_dir=TEXT_DIR,
    tokenizer=tokenizer,
    transform=transform,
    video_num_frames=8,
    skeleton_max_persons=4,
    selected_keypoints=SELECTED_KEYPOINT_INDICES,
)
test_set = NurViDRGBSkeletonTextDataset(
    test_annotations,
    video_dir=VIDEO_DIR,
    skeleton_dir=SKELETON_DIR,
    text_dir=TEXT_DIR,
    tokenizer=tokenizer,
    transform=transform,
    video_num_frames=8,
    skeleton_max_persons=4,
    selected_keypoints=SELECTED_KEYPOINT_INDICES,
)

training_generator = DataLoader(training_set, batch_size=batch_size, shuffle=True, num_workers=3, collate_fn=collate_fn)
validation_generator = DataLoader(validation_set, batch_size=batch_size, shuffle=False, num_workers=3, collate_fn=collate_fn)
test_generator = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=3, collate_fn=collate_fn)

print(f"Training samples: {len(training_set)}")
print(f"Validation samples: {len(validation_set)}")
print(f"Test samples: {len(test_set)}")
if len(training_set) == 0 or len(validation_set) == 0 or len(test_set) == 0:
    raise ValueError("RGB+skeleton+text fusion dataset is empty after split.")

sample_video, sample_skeleton, _, _ = training_set[0]
print("Initializing Model...")
model = RGBSkeletonTextLoRAFusion(
    rgbskeleton_fusion_ckpt_path=RGBSKELETON_FUSION_CKPT,
    text_ckpt_path=TEXT_CKPT,
    skeleton_shape=tuple(sample_skeleton.shape),
    num_classes=177,
    vision_num_frames=sample_video.shape[0],
)
model = model.to(device)

lr = 1e-4
wt_decay = 1e-4
criterion = CrossEntropyLoss()
optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wt_decay)
scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)

epoch_loss_train, epoch_loss_val = [], []
epoch_acc_train, epoch_acc_val = [], []
best_accuracy = 0.0

print("Begin Training...")
for epoch in range(max_epochs):
    model.train()
    train_loss, train_acc, train_cnt = 0.0, 0.0, 0

    for video_inputs, skeleton_inputs, text_inputs, targets in training_generator:
        if video_inputs is None:
            continue
        video_inputs = video_inputs.to(device)
        skeleton_inputs = skeleton_inputs.to(device)
        text_inputs = {key: val.to(device) for key, val in text_inputs.items()}
        targets = targets.to(device)

        optimizer.zero_grad()
        predictions = model(video_inputs, skeleton_inputs, text_inputs)
        loss = criterion(predictions, targets)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * len(targets)
        train_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
        train_cnt += len(targets)

    if train_cnt == 0:
        raise ValueError("No valid RGB+skeleton+text fusion training batches were produced.")

    train_loss /= train_cnt
    train_acc = train_acc * 100.0 / train_cnt
    epoch_loss_train.append(train_loss)
    epoch_acc_train.append(train_acc)
    print(f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, Loss: {train_loss:.5f}")
    scheduler.step()

    val_loss, val_acc = evaluate_model(model, validation_generator, device, criterion, "validation")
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
    test_loss, test_acc = evaluate_model(model, test_generator, device, criterion, "test")
    print(f"Best Checkpoint Test Acc: {test_acc:.2f}%, Loss: {test_loss:.5f}")

get_plot(PATH, epoch_acc_train, epoch_acc_val, "Accuracy-" + exp, "Train Accuracy", "Validation Accuracy", "Epochs", "Accuracy")
get_plot(PATH, epoch_loss_train, epoch_loss_val, "Loss-" + exp, "Train Loss", "Validation Loss", "Epochs", "Loss")
