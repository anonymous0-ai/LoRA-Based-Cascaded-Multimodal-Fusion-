"""
This is a simple fusion model that uses both video and text data,
computes their features using single modality models (LoRA-enhanced TimeSformer and BERT),
and concatenates the final embeddings of each model before performing final action recognition.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel
from timesformer_pytorch import TimeSformer

# Define the LoRA module
class LoRA(nn.Module):
    def __init__(self, input_dim, output_dim, rank=16, dropout_rate=0.3):
        super(LoRA, self).__init__()
        self.down_proj = nn.Linear(input_dim, rank, bias=False)
        self.dropout = nn.Dropout(dropout_rate)
        self.up_proj = nn.Linear(rank, output_dim, bias=False)

    def forward(self, x):
        return self.up_proj(self.dropout(self.down_proj(x)))


class LoRAWrapper(nn.Module):
    def __init__(self, original_layer, rank=16, dropout_rate=0.3):
        super(LoRAWrapper, self).__init__()
        self.original_layer = original_layer
        self.lora = LoRA(original_layer.in_features, original_layer.out_features, rank, dropout_rate)

    def forward(self, x):
        return self.original_layer(x) + self.lora(x)

# # Video-only model with LoRA added (TimeSformer)
# class VideoOnlyModelWithLoRA(nn.Module):
#     def __init__(self, num_frames=8, image_size=224, patch_size=16, dim=768, depth=12, heads=8, lora_rank=16, pretrained_weights_path=None, num_classes=177):
#         super(VideoOnlyModelWithLoRA, self).__init__()
#         self.output_dim = dim
#         self.base_model = TimeSformer(
#             dim=dim,
#             image_size=image_size,
#             patch_size=patch_size,
#             num_frames=num_frames,
#             depth=depth,
#             heads=heads,
#             dim_head=dim // heads,
#             attn_dropout=0.0,
#             ff_dropout=0.0,
#             rotary_emb=True,
#             shift_tokens=False,
#             num_classes=num_classes
#         )

#         # Load pretrained weights if provided
#         if pretrained_weights_path:
#             try:
#                 pretrained_weights = torch.load(pretrained_weights_path)
#                 self.base_model.load_state_dict(pretrained_weights, strict=False)
#                 print(f"Pretrained weights loaded successfully from {pretrained_weights_path}")
#             except Exception as e:
#                 print(f"Error loading pretrained weights from {pretrained_weights_path}: {e}")

#         self.freeze_base_model()
#         self.add_lora_layers(lora_rank)

#     def freeze_base_model(self):
#         for param in self.base_model.parameters():
#             param.requires_grad = False

#     def add_lora_layers(self, lora_rank):
#         lora_targets = []
#         for name, module in self.base_model.named_modules():
#             if isinstance(module, nn.Linear):
#                 lora_targets.append((name, module))

#         for name, module in lora_targets:
#             print(f"Adding LoRA to layer: {name}")
#             setattr(self.base_model, name, LoRA(module.in_features, module.out_features, rank=lora_rank))

#     def forward(self, x):
#         outputs=self.base_model(x)
#         hidden_state = outputs.layers
#         return hidden_state


import torch
import torch.nn as nn
from timesformer_pytorch import TimeSformer  # Ensure you have the TimeSformer package installed

# Define the LoRA module
class LoRA(nn.Module):
    def __init__(self, input_dim, output_dim, rank=16, dropout_rate=0.3):
        super(LoRA, self).__init__()
        self.down_proj = nn.Linear(input_dim, rank, bias=False)
        self.dropout = nn.Dropout(dropout_rate)
        self.up_proj = nn.Linear(rank, output_dim, bias=False)

    def forward(self, x):
        return self.up_proj(self.dropout(self.down_proj(x)))


# Video-only model with LoRA added
class VideoOnlyModelWithLoRA(nn.Module):
    def __init__(self, num_frames=8, image_size=224, patch_size=16, dim=768, depth=12, heads=8, lora_rank=16, pretrained_weights_path=None, num_classes=177):
        super(VideoOnlyModelWithLoRA, self).__init__()
        self.output_dim = dim
        self.base_model = TimeSformer(
            dim=dim,
            image_size=image_size,
            patch_size=patch_size,
            num_frames=num_frames,
            depth=depth,
            heads=heads,
            dim_head=dim // heads,
            attn_dropout=0.0,
            ff_dropout=0.0,
            rotary_emb=True,
            shift_tokens=False,
            num_classes=num_classes
        )

        # Load pretrained weights if provided
        if pretrained_weights_path:
            try:
                pretrained_weights = torch.load(pretrained_weights_path)
                self.base_model.load_state_dict(pretrained_weights, strict=False)
                print(f"Pretrained weights loaded successfully from {pretrained_weights_path}")
            except Exception as e:
                print(f"Error loading pretrained weights from {pretrained_weights_path}: {e}")

        self.freeze_base_model()
        self.add_lora_layers(lora_rank)
        self.base_model.to_out = nn.Identity()

    def freeze_base_model(self):
        for param in self.base_model.parameters():
            param.requires_grad = False

    def add_lora_layers(self, lora_rank):
        for name, module in self.base_model.named_modules():
            if isinstance(module, nn.Linear):
                parent_module = self.get_parent_module(name)
                setattr(parent_module, name.split('.')[-1], LoRAWrapper(module, rank=lora_rank))

    def get_parent_module(self, name):
        # Utility to fetch the parent module given the full layer name
        modules = name.split('.')
        current_module = self.base_model
        for mod in modules[:-1]:  # Traverse until the second last module
            current_module = getattr(current_module, mod)
        return current_module

    def forward(self, x):
        # Use the library's native forward path so patch extraction/tokenization
        # stays consistent with the installed TimeSformer implementation.
        video_features = self.base_model(x)
        if video_features.ndim > 2:
            return video_features.mean(dim=1)
        return video_features

# Text-only model with LoRA added (BERT)
class TextOnlyModelWithLoRA(nn.Module):
    def __init__(self, pretrained_model_name='bert-base-uncased', lora_rank=16):
        super(TextOnlyModelWithLoRA, self).__init__()
        self.base_model = BertModel.from_pretrained(pretrained_model_name)

        self.freeze_base_model()
        self.add_lora_layers(lora_rank)

    def freeze_base_model(self):
        for param in self.base_model.parameters():
            param.requires_grad = False

    def add_lora_layers(self, lora_rank):
        lora_targets = []
        for name, module in self.base_model.named_modules():
            if isinstance(module, nn.Linear):
                lora_targets.append((name, module))

        for name, module in lora_targets:
            print(f"Adding LoRA to layer: {name}")
            parent_module = self.get_parent_module(name)
            setattr(parent_module, name.split('.')[-1], LoRAWrapper(module, rank=lora_rank))

    def get_parent_module(self, name):
        modules = name.split('.')
        current_module = self.base_model
        for mod in modules[:-1]:
            current_module = getattr(current_module, mod)
        return current_module

    def forward(self, text_inputs):
        outputs = self.base_model(**text_inputs)
        hidden_state = outputs.last_hidden_state
        cls_token = hidden_state[:, 0, :]  # Use [CLS] token
        return cls_token

# Late fusion model combining video and text modalities
class FirstLevelLateFusionModelWithLoRA(nn.Module):
    def __init__(self, video_pretrained_weights=None, text_pretrained_weights=None, fused_embed_dim=512, num_classes=177):
        super(FirstLevelLateFusionModelWithLoRA, self).__init__()

        # Initialize video and text models
        self.video_model = VideoOnlyModelWithLoRA(
            pretrained_weights_path=video_pretrained_weights,
            num_classes=num_classes,
        )
        self.text_model = TextOnlyModelWithLoRA(pretrained_model_name='bert-base-uncased')

        video_out_dim = self.video_model.output_dim  # From TimeSformer configuration
        text_out_dim = self.text_model.base_model.config.hidden_size  # From BERT configuration

        # Fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(video_out_dim + text_out_dim, fused_embed_dim),
            nn.ReLU(),
            nn.Linear(fused_embed_dim, num_classes)
        )

    def forward(self, video_inputs, text_inputs):
        video_output = self.video_model(video_inputs)
        text_output = self.text_model(text_inputs)

        # Concatenate features
        fused_features = torch.cat((video_output, text_output), dim=1)

        # Classification head
        return self.fusion_layer(fused_features)
