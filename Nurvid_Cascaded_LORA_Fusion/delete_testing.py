import os
import json
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import BertTokenizer
from sklearn.model_selection import train_test_split
from torch.nn import CrossEntropyLoss,BCEWithLogitsLoss
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from Make_Dataset import NurViDDataset
from timesformer_pytorch import TimeSformer
#from Model.fusion_audio_vision import FirstLevelLateFusionModelWithLoRA as ActRecogTransformer
import config as cfg

# Experiment setup
exp = 'nurvid-exp-1-transformer'
if not os.path.exists('exps/' + exp + '/'):
    os.makedirs('exps/' + exp + '/')
PATH = 'exps/' + exp + '/'
num_classes=177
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
TEXT_DIR = cfg.file_paths['TEXT_DIR']

# Load annotations from JSON
with open(ANNOTATIONS_FILE, 'r') as f:
    annotations = json.load(f)

# Filter only available videos in the folder
video_ids = [os.path.splitext(v)[0] for v in os.listdir(VIDEO_DIR) if v.endswith('.mp4')]
filtered_annotations = {vid: annotations[vid] for vid in video_ids if vid in annotations}

# Split video IDs into training and validation sets
train_ids, val_ids = train_test_split(list(filtered_annotations.keys()), test_size=0.2, random_state=42)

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

# Collate function for handling batch data
def collate_fn(batch):
    batch = [(v, t, y) for v, t, y in batch if v is not None and t is not None]
    if not batch:
        return None, None, None
    videos, texts, targets = zip(*batch)
    videos = torch.stack(videos)
    text_keys = texts[0].keys()
    texts_collated = {key: torch.cat([t[key] for t in texts], dim=0) for key in text_keys}
    targets =torch.stack(targets)
    return videos, texts_collated, targets


def collate_fn(batch):
    # Filter out invalid data (where video or text is None)
    batch = [(v, t, y) for v, t, y in batch if v is not None and t is not None and y is not None]

    print(batch)
    if not batch:  # Handle empty batches
        return None, None, None

    # Separate videos, texts, and targets
    videos, texts, targets = zip(*batch)

    # Stack video tensors
    videos = torch.stack(videos) if all(v is not None for v in videos) else None

    # Collate text inputs (assuming texts are BatchEncoding objects)
    text_keys = texts[0].keys()  # Get keys like input_ids, attention_mask
    texts_collated = {key: torch.stack([t[key] for t in texts]) for key in text_keys}
    # Only include `input_ids` and `attention_mask`
    texts_collated = {
        "input_ids": torch.cat([t["input_ids"] for t in texts], dim=0),
        "attention_mask": torch.cat([t["attention_mask"] for t in texts], dim=0),
    }
    # Process targets
    if isinstance(targets[0], list):  # Handle nested lists
        max_len = max(len(t) for t in targets)
        padded_targets = [t + [-1] * (max_len - len(t)) for t in targets]  # Pad with -1
        targets = torch.tensor(padded_targets, dtype=torch.long)
    else:
        #targets = torch.tensor(targets, dtype=torch.long)  # Standard case
        targets = torch.stack(targets)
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
    # Stack multi-label targets
    targets = torch.stack(targets)
    #
    return videos, texts_collated, targets

# DataLoaders
training_generator = DataLoader(training_set, batch_size=params['batch_size'], shuffle=params['shuffle'],
                                num_workers=params['num_workers'], collate_fn=collate_fn)
validation_generator = DataLoader(validation_set, batch_size=params['batch_size'], shuffle=False,
                                  num_workers=params['num_workers'], collate_fn=collate_fn)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import vit_b_16
from transformers import BertTokenizer, BertModel
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.nn import CrossEntropyLoss


# Define the Text Model
class TextModel(nn.Module):
    def __init__(self):
        super(TextModel, self).__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.fc = nn.Linear(self.bert.config.hidden_size, 128)  # Project to 128 dimensions

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        second_last_layer = outputs.last_hidden_state.mean(dim=1)  # Pooling
        reduced_features = self.fc(second_last_layer)
        return reduced_features


# # Define the Video Model
# class VideoModel(nn.Module):
#     def __init__(self, pretrained_weights=None):
#         super(VideoModel, self).__init__()
#         #self.vit = vit_b_16(pretrained=pretrained_weights is None)
#         self.vit = vit_b_16(weights="IMAGENET1K_V1")
#         if pretrained_weights:
#             checkpoint = torch.load(pretrained_weights)
#             self.vit.load_state_dict(checkpoint['model'], strict=False)
#         self.vit.heads = nn.Identity()  # Remove classification head
#         self.fc = nn.Linear(768, 128)  # Project to 128 dimensions

#     def forward(self, video_frames):
#         second_last_layer = self.vit(video_frames)  # Extract features
#         reduced_features = self.fc(second_last_layer)
#         return reduced_features



# class VideoModel(nn.Module):
#     def __init__(self, pretrained_weights=None):
#         super(VideoModel, self).__init__()
#         self.timesformer = TimeSformer(
#             dim=768,
#             image_size=224,
#             patch_size=16,
#             num_frames=8,  # Set appropriate number of frames
#             depth=12,
#             heads=12,
#             dim_head=64,
#             attn_dropout=0.1,
#             ff_dropout=0.1,
#         )
#         if pretrained_weights:
#             checkpoint = torch.load(pretrained_weights)
#             self.timesformer.load_state_dict(checkpoint, strict=Falase) #checkpoint['model'], strict=False)

#         self.fc = nn.Linear(768, 128)  # Project to 128 dimensions

#     def forward(self, video_frames):
#         video_features = self.timesformer(video_frames)  # (batch_size, 768)
#         reduced_features = self.fc(video_features)  # (batch_size, 128)
#         return reduced_features
# from timesformer_pytorch import TimeSformer

# class VideoModel(nn.Module):
#     def __init__(self, pretrained_weights=None, num_classes=1):
#         super(VideoModel, self).__init__()
#         self.timesformer = TimeSformer(
#             dim=768,
#             image_size=224,
#             patch_size=16,
#             num_frames=8,  # Adjust based on your video frame count
#             depth=12,
#             heads=12,
#             dim_head=64,
#             attn_dropout=0.1,
#             ff_dropout=0.1,
#             num_classes=num_classes  # Add num_classes argument
#         )
#         if pretrained_weights:
#             checkpoint = torch.load(pretrained_weights)
#             self.timesformer.load_state_dict(checkpoint, strict=False) #['model'], strict=False)

#         # Remove classification head for feature extraction
#         self.timesformer.cls_token = nn.Identity()
#         self.fc = nn.Linear(768, 128)  # Project to 128 dimensions

#     def forward(self, video_frames):
#         # Pass video frames through TimeSformer
#         video_features = self.timesformer(video_frames)  # (batch_size, 768)
#         reduced_features = self.fc(video_features)  # (batch_size, 128)
#         return reduced_features

class VideoModel(nn.Module):
    def __init__(self, pretrained_weights=None, num_classes=177):
        super(VideoModel, self).__init__()
        self.timesformer = TimeSformer(
            dim=768,
            image_size=224,
            patch_size=16,
            num_frames=8,
            depth=12,
            heads=12,
            dim_head=64,
            attn_dropout=0.1,
            ff_dropout=0.1,
            num_classes=num_classes
        )
        if pretrained_weights:
            checkpoint = torch.load(pretrained_weights)
            self.timesformer.load_state_dict(checkpoint, strict=False)

        #self.fc = nn.Linear(768, 128)  # Project to 128 dimensions
        self.fc = nn.Linear(num_classes, 128)

    def forward(self, video_frames):
        # Get features from TimeSformer
        features = self.timesformer(video_frames)  # (batch_size, num_classes)
        
        # If cls_token is not required, apply an operation to extract relevant features
        if features.ndim == 2:  # Check for feature dimensionality
            reduced_features = self.fc(features)  # (batch_size, 128)
        else:
            # If features include cls_token or extra dimensions, handle accordingly
            reduced_features = self.fc(features.mean(dim=1))  # Pool across tokens
        
        return reduced_features
    
# Define the Fusion Model
class ActRecogTransformer(nn.Module):
    def __init__(self, video_pretrained_weights=None,num_classes=177):
        super(ActRecogTransformer, self).__init__()
        self.text_model = TextModel()
        self.video_model = VideoModel(pretrained_weights=video_pretrained_weights)
        self.fc_fusion = nn.Linear(128 + 128, 64)  # Final fusion layer
        self.fc_output = nn.Linear(64, num_classes)  # Assuming 10 output classes

    def forward(self, video_inputs, text_inputs):
        text_features = self.text_model(**text_inputs)
        video_features = self.video_model(video_inputs)
        fused_features = torch.cat((text_features, video_features), dim=1)
        fusion_output = self.fc_fusion(fused_features)
        output = self.fc_output(fusion_output)
        return output

# Initialize model
print("Initializing Model...")
video_pretrained_weights = "/home/mereddd/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/Model/Pretrained_weights/TimeSformer_divST_32x32_224_HowTo100M.pyth"
model = ActRecogTransformer(video_pretrained_weights=video_pretrained_weights)
model = model.to(device)

# Training setup
lr = 0.0025
wt_decay = 5e-4
criterion = CrossEntropyLoss()
criterion = BCEWithLogitsLoss()
optimizer = SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wt_decay)
scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)

# Training loop
print("Begin Training...")
best_accuracy = 0.0
for epoch in range(max_epochs):
    # Training phase
    model.train()
    train_loss, train_acc, train_cnt = 0.0, 0.0, 0
    for video_inputs, text_inputs, targets in training_generator:
        if video_inputs is not None:
            video_inputs = video_inputs.to(device)
        text_inputs = {key: val.to(device) for key, val in text_inputs.items()}
        targets = targets.to(device)
        targets_one_hot = torch.zeros((targets.size(0), num_classes), device=targets.device)
        for i, row in enumerate(targets):
            targets_one_hot[i, row[row >= 0].long()] = 1  # Ignore invalid labels (-1)


        optimizer.zero_grad()
        print('#note:targets',targets_one_hot.shape,targets_one_hot)
        print('#note:video_inputs',video_inputs.shape,video_inputs)
        predictions = model(video_inputs, text_inputs)
        print('#note:predictions',predictions.shape,predictions)
        loss = criterion(predictions, targets_one_hot)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * len(targets)
        # train_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
        train_cnt += len(targets)
        # Convert predictions to binary labels using a threshold
        binary_predictions = (torch.sigmoid(predictions) > 0.5).int()

        # Compute accuracy for multi-label classification
        train_acc += (binary_predictions == targets.int()).sum().item() / targets.numel()  # Average accuracy across all labels

    train_loss /= train_cnt
    train_acc = train_acc * 100.0 / train_cnt
    print(f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, Loss: {train_loss:.5f}")
    scheduler.step()

    # Validation phase
    model.eval()
    val_loss, val_acc, val_cnt = 0.0, 0.0, 0.0
    with torch.no_grad():
        for video_inputs, text_inputs, targets in validation_generator:
            video_inputs = video_inputs.to(device)
            text_inputs = {key: val.to(device) for key, val in text_inputs.items()}
            targets = targets.to(device)
            print(text_inputs, '#'*100,text_inputs.shape)
            predictions = model(video_inputs, text_inputs)
            loss = criterion(predictions, targets)

            val_loss += loss.item() * len(targets)
            val_acc += (torch.argmax(predictions, dim=1) == targets).sum().item()
            val_cnt += len(targets)

    val_loss /= val_cnt
    val_acc = val_acc * 100.0 / val_cnt
    print(f"Epoch {epoch}: Val Acc: {val_acc:.2f}%, Loss: {val_loss:.5f}")

    # Save the best model
    if val_acc > best_accuracy:
        best_accuracy = val_acc
        torch.save(model.state_dict(), os.path.join(PATH, "best_model.pt"))
        print("Saved Best Model")

print(f"Training Complete! Best Validation Accuracy: {best_accuracy:.2f}%")
