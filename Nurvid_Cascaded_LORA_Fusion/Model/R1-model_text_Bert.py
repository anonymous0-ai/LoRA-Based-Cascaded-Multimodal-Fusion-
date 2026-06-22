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
    def __init__(self, input_dim, output_dim, rank=8, dropout_rate=0.3):
        super(LoRA, self).__init__()
        self.down_proj = nn.Linear(input_dim, rank, bias=False)
        self.dropout = nn.Dropout(dropout_rate)
        self.up_proj = nn.Linear(rank, output_dim, bias=False)

    def forward(self, x):
        return self.up_proj(self.dropout(self.down_proj(x)))



# Video-only model with LoRA added (TimeSformer)
class VideoOnlyModelWithLoRA(nn.Module):
    def __init__(self, num_frames=8, image_size=224, patch_size=16, dim=768, depth=12, heads=8, lora_rank=8, pretrained_weights_path=None, num_classes=177,mlp_dim=3072,):
        super(VideoOnlyModelWithLoRA, self).__init__()
        self.output_dim = dim  # Store the `dim` value explicitly

        self.base_model = TimeSformer(
            dim=dim,
            image_size=image_size,
            patch_size=patch_size,
            num_frames=num_frames,
            depth=depth,
            heads=heads,
            dim_head=dim // heads,
            attn_dropout=0.0,        # Optional, set to a value if needed
            ff_dropout=0.0,          # Optional, set to a value if needed
            rotary_emb=True,         # Optional, enable for better positional embeddings
            shift_tokens=False,      # Optional, enable for temporal token shifts
            num_classes=num_classes  # Output classes, set as per your dataset
        )


        # Load pretrained weights if provided
        if pretrained_weights_path:
            try:
                pretrained_weights = torch.load(pretrained_weights_path)
                self.base_model.load_state_dict(pretrained_weights, strict=False)
                print(f"Pretrained weights loaded successfully from {pretrained_weights_path}")
            except Exception as e:
                print(f"Error loading pretrained weights from {pretrained_weights_path}: {e}")

        # Add LoRA layers to TimeSformer
        self.lora_adapters = nn.ModuleList([
            LoRA(dim, dim, rank=lora_rank) for _ in range(depth)
        ])

    def forward(self, x):
        x = self.base_model(x)
        for lora_layer in self.lora_adapters:
            x = lora_layer(x) + x
        return x

# Text-only model with LoRA added (BERT)
class TextOnlyModelWithLoRA(nn.Module):
    def __init__(self, pretrained_model_name='bert-base-uncased', lora_rank=8):
        super(TextOnlyModelWithLoRA, self).__init__()
        self.base_model = BertModel.from_pretrained(pretrained_model_name)
        # Add LoRA layers to BERT
        self.lora_adapters = nn.ModuleList([
            LoRA(self.base_model.config.hidden_size, self.base_model.config.hidden_size, rank=lora_rank)
            for _ in range(self.base_model.config.num_hidden_layers)
        ])

    def forward(self, inputs):
        outputs = self.base_model(**inputs)
        hidden_state = outputs.last_hidden_state
        cls_token = hidden_state[:, 0, :]  # Use [CLS] token
        for lora_layer in self.lora_adapters:
            cls_token = lora_layer(cls_token) + cls_token
        return cls_token


# Late fusion model combining video and text modalities
class FirstLevelLateFusionModelWithLoRA(nn.Module):
    def __init__(self, video_pretrained_weights=None, text_pretrained_weights=None, fused_embed_dim=512, num_classes=177):
        """
        Initialize the late fusion model with pretrained weights for video and text models.

        Args:
            video_pretrained_weights (str): Path to pretrained weights for the TimeSformer model.
            text_pretrained_weights (str): Path to pretrained weights for the BERT model.
            fused_embed_dim (int): Dimension of the fused feature space.
            num_classes (int): Number of output classes.
        """
        super(FirstLevelLateFusionModelWithLoRA, self).__init__()
        
        # Initialize video and text models
        self.video_model = VideoOnlyModelWithLoRA(pretrained_weights_path=video_pretrained_weights, num_classes=num_classes)
        self.text_model = TextOnlyModelWithLoRA(pretrained_model_name='bert-base-uncased')

        # Extract output dimensions directly
        video_out_dim = self.video_model.output_dim  # Use stored `dim` value from the video model
        text_out_dim = self.text_model.base_model.config.hidden_size  # From BERT configuration

        # Fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(video_out_dim + text_out_dim, fused_embed_dim),
            nn.ReLU(),
            nn.Linear(fused_embed_dim, num_classes)
        )

    def forward(self, video_inputs, text_inputs):
        """
        Perform forward pass for late fusion model.

        Args:
            video_inputs (torch.Tensor): Input tensor for the video modality.
            text_inputs (dict): Input dictionary for the text modality (from tokenizer).

        Returns:
            torch.Tensor: Log-softmax output predictions.
        """
        # Forward pass through video and text models
        video_output = self.video_model(video_inputs)
        text_output = self.text_model(text_inputs)

        # Concatenate features
        fused_features = torch.cat((video_output, text_output), dim=1)

        # Classification head
        return F.log_softmax(self.fusion_layer(fused_features), dim=1)
