

import os
import json
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt
from transformers import BertTokenizer
from sklearn.model_selection import train_test_split
from Make_Dataset import NurViDDataset
from Model.model_audio_only import TextOnlyModelWithLoRA as ActRecogTransformer
import config as cfg

# Experiment setup
exp = 'nurvid-exp-1-transformer-model_vision_only'
if not os.path.exists('exps/' + exp + '/'):
    os.makedirs('exps/' + exp + '/')
PATH = 'exps/' + exp + '/'

# Check CUDA availability
print("Using CUDA...")
use_cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")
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
TEXT_DIR = cfg.file_paths.get('TEXT_DIR')

# Load annotations from JSON
with open(ANNOTATIONS_FILE, 'r') as f:
    annotations = json.load(f)

# Filter only available videos in the folder
video_ids = [os.path.splitext(v)[0] for v in os.listdir(VIDEO_DIR) if v.endswith('.mp4')]
filtered_annotations = {vid: annotations[vid] for vid in video_ids if vid in annotations}


# Limit annotations to 20 records for the trial
trial_annotations = {k: filtered_annotations[k] for k in list(filtered_annotations.keys())[:20]}


# Split video IDs into training and validation sets
train_ids, val_ids = train_test_split(list(filtered_annotations.keys()), test_size=0.5, random_state=42)


# Create dictionaries for training and validation annotations
train_annotations = {vid: filtered_annotations[vid] for vid in train_ids}
val_annotations = {vid: filtered_annotations[vid] for vid in val_ids}

# Define transformations for video and tokenizer for text
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Create datasets
training_set = NurViDDataset(
    annotations=train_annotations,
    video_dir=VIDEO_DIR,
    text_dir=TEXT_DIR,
    transform=transform,
    tokenizer=tokenizer
)
validation_set = NurViDDataset(
    annotations=val_annotations,
    video_dir=VIDEO_DIR,
    text_dir=TEXT_DIR,
    transform=transform,
    tokenizer=tokenizer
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

# def collate_fn(batch):
#     # Filter out invalid data (where video or text is None)
#     batch = [(v, t, y) for v, t, y in batch if v is not None and t is not None]
    
#     if not batch:  # Handle empty batches
#         return None, None, None
    
#     # Separate videos, texts, and targets
#     videos, texts, targets = zip(*batch)

#     # Stack video tensors
#     videos = torch.stack(videos)

#     # Collate text inputs
#     text_keys = texts[0].keys()
#     texts_collated = {key: torch.cat([t[key] for t in texts], dim=0) for key in text_keys}

#     # Process targets
#     if isinstance(targets[0], list):  # Handle nested lists
#         max_len = max(len(t) for t in targets)
#         padded_targets = [t + [-1] * (max_len - len(t)) for t in targets]  # Pad with -1
#         targets = torch.tensor(padded_targets, dtype=torch.long)
#     else:
#         targets = torch.tensor(targets, dtype=torch.long)  # Standard case

#     return videos, texts_collated, targets

def collate_fn(batch):
    # Filter out invalid data (where video or text is None)
    batch = [(v, t, y) for v, t, y in batch if v is not None or t is not None]

    if not batch:  # Handle empty batches
        return None, None, None

    # Separate videos, texts, and targets
    videos, texts, targets = zip(*batch)

    # Stack video tensors
    videos = torch.stack(videos) if all(v is not None for v in videos) else None

    # Collate text inputs (assuming texts are BatchEncoding objects)
    text_keys = texts[0].keys()  # Get keys like input_ids, attention_mask
    texts_collated = {key: torch.stack([t[key] for t in texts]) for key in text_keys}

    # Process targets
    if isinstance(targets[0], list):  # Handle nested lists
        max_len = max(len(t) for t in targets)
        padded_targets = [t + [-1] * (max_len - len(t)) for t in targets]  # Pad with -1
        targets = torch.tensor(padded_targets, dtype=torch.long)
    else:
        targets = torch.tensor(targets, dtype=torch.long)  # Standard case

    return videos, texts_collated, targets


def collate_fn(batch):
    # Filter out invalid data (where video or text is None)
    batch = [(v, t, y) for v, t, y in batch if v is not None or t is not None]

    if not batch:  # Handle empty batches
        return None, None, None

    # Separate videos, texts, and targets
    videos, texts, targets = zip(*batch)

    # Stack video tensors
    videos = torch.stack(videos)

    # Collate text inputs
    text_keys = texts[0].keys()
    texts_collated = {key: torch.cat([t[key] for t in texts], dim=0) for key in text_keys}

    # Pad targets if they are sequences of varying lengths
    if isinstance(targets[0], list):  # Handle nested lists (variable length)
        max_len = max(len(t) for t in targets)
        padded_targets = [t + [-1] * (max_len - len(t)) for t in targets]  # Pad with -1
        targets = torch.tensor(padded_targets, dtype=torch.long)
    else:
        targets = torch.tensor(targets, dtype=torch.long)  # Standard case

    return videos, texts_collated, targets


def collate_fn(batch):
    # Filter out invalid samples (only if y is None)
    valid_batch = [(v, t, y) for v, t, y in batch if y is not None and y is not -1]

    if not valid_batch:  # Handle empty batches
        raise ValueError("Empty batch encountered in collate_fn. Check dataset for invalid samples.")

    # Separate videos, texts, and targets
    videos, texts, targets = zip(*valid_batch)

    # print(len(texts))
    print(texts)
    # Handle video inputs
    if any(v is not None for v in videos):  # If any valid video exists
        videos = torch.stack([v if v is not None else torch.zeros_like(videos[0]) for v in videos])
    else:
        # Assign None-like placeholders with consistent shape for videos
        placeholder_video = torch.zeros_like(videos[0])  # Example placeholder tensor
        videos = torch.stack([placeholder_video for _ in videos])

    # Handle text inputs
    if any(t is not None for t in texts):  # If any valid text exists
        texts = [t if t is not None else {key: None for key in texts[0].keys()} for t in texts]
        text_keys = texts[0].keys()  # Get keys like input_ids, attention_mask
        texts_collated = {key: torch.cat(
            [t[key] if t[key] is not None else torch.zeros_like(texts[0][key]) for t in texts],
            dim=0
        ) for key in text_keys}
    else:
        # Assign None-like placeholders with consistent shape for texts
        text_keys = texts[0].keys()
        texts_collated = {key: torch.zeros((len(texts), *texts[0][key].shape[1:]), dtype=torch.long) for key in text_keys}

    # Process targets (convert to tensor, including -1)
    targets = torch.tensor(targets, dtype=torch.long)

    return videos, texts_collated, targets



def collate_fn(batch):
    # Filter out invalid data
    batch = [(v, t, y) for v, t, y in batch if v is not None and t is not None]
    #
    if not batch:  # Handle empty batches
        return None, None, None
    #
    videos, texts, targets = zip(*batch)
    #
    # Stack videos
    videos = torch.stack(videos)
    #
    # Collate text inputs
    text_keys = texts[0].keys()
    # texts_collated = {key: torch.cat([t[key] for t in texts], dim=0) for key in text_keys}
    texts_collated = {
        "input_ids": torch.cat([t["input_ids"] for t in texts], dim=0),
        "attention_mask": torch.cat([t["attention_mask"] for t in texts], dim=0),
    }
    #
    targets = torch.stack(targets)
    #
    return videos, texts_collated, targets

# def collate_fn_1(batch):
#     # Separate valid samples: y must not be None or -1
#     #valid_batch = [(v, t, y) for v, t, y in batch if y is not None ]
#     valid_batch = [(v, t, y) for v, t, y in batch if v is not None and t is not None and y is not None]
#     if not valid_batch:  # Handle empty batches
#         raise ValueError("Empty batch encountered in collate_fn. Check dataset for invalid samples.")

#     # Separate videos, texts, and targets
#     videos, texts, targets = zip(*valid_batch)

#     # Stack video tensors (allow None for videos)
#     videos = torch.stack([v for v in videos if v is not None]) if any(v is not None for v in videos) else None

#     # Collate text inputs (allow None for texts)
#     if any(t is not None for t in texts):  # If any text data exiYsts
#         text_keys = texts[0].keys()  # Get keys like input_ids, attention_mask
#         texts_collated = {
#             key: torch.stack([t[key] for t in texts if t is not None])
#             for key in text_keys
#         }
#     else:
#         texts_collated = None  # No valid text data

#     # Process targets (convert to tensor)
#     targets = torch.tensor(targets, dtype=torch.long)

#     return videos, texts_collated, targets

# Data loaders
# training_generator = DataLoader(training_set, **params)
# validation_generator = DataLoader(validation_set, **params)

training_generator = DataLoader(training_set, batch_size=8, shuffle=True, num_workers=3, collate_fn=collate_fn)
validation_generator = DataLoader(validation_set, batch_size=8, shuffle=False, num_workers=3, collate_fn=collate_fn)


print(f"Training samples: {len(training_set)}")
print(f"Validation samples: {len(validation_set)}")

# Initialize model
print("Initializing Model...")
#video_pretrained_weights="/home/mereddd/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/Model/Pretrained_weights/TimeSformer_divST_32x32_224_HowTo100M.pyth"
model = ActRecogTransformer()
model = model.to(device)

# Training setup
lr = 0.0025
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
    for video_inputs, text_inputs, targets in training_generator:
        if text_inputs is None:
            continue
        print(video_inputs, text_inputs, targets)
        # Handle missing modalities
        video_inputs = video_inputs.to(device) if video_inputs is not None else None
        text_inputs = {key: val.to(device) for key, val in text_inputs.items()} if text_inputs else None
        targets = targets.to(device)

        optimizer.zero_grad()
        predictions = model(video_inputs, text_inputs)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * len(targets)
        train_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
        train_cnt += len(targets)
    
    train_loss /= train_cnt
    train_acc = train_acc * 100.0 / train_cnt
    epoch_loss_train.append(train_loss)
    epoch_acc_train.append(train_acc)
    print(f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, Loss: {train_loss:.5f}")
    scheduler.step()

    # Validation phase
    model.eval()
    val_loss, val_acc, val_cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for video_inputs, text_inputs, targets in validation_generator:
            if text_inputs is None:
                continue
            # Handle missing modalities
            video_inputs = video_inputs.to(device) if video_inputs is not None else None
            text_inputs = {key: val.to(device) for key, val in text_inputs.items()} if text_inputs else None
            targets = targets.to(device)
            predictions = model(video_inputs, text_inputs)
            loss = criterion(predictions, targets)
            val_loss += loss.item() * len(targets)
            val_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
            val_cnt += len(targets)
    
    val_loss /= val_cnt
    val_acc = val_acc * 100.0 / val_cnt
    epoch_loss_val.append(val_loss)
    epoch_acc_val.append(val_acc)
    print(f"Epoch {epoch}: Val Acc: {val_acc:.2f}%, Loss: {val_loss:.5f}")

    # Save the best model
    if val_acc > best_accuracy:
        best_accuracy = val_acc
        torch.save(model.state_dict(), PATH + "best_model.pt")
        print(f"Saved Best Model at: {PATH}best_model.pt")

print(f"Training Complete! Best Validation Accuracy: {best_accuracy:.2f}%")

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
