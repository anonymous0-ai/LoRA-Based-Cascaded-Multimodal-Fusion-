import torch
import torch.nn as nn
import torch.nn.functional as F


# Define the LoRA module
class LoRA(nn.Module):
    def __init__(self, input_dim, output_dim, rank=8, dropout_rate=0.3):
        super(LoRA, self).__init__()
        self.down_proj = nn.Linear(input_dim, rank, bias=False)
        self.dropout = nn.Dropout(dropout_rate)
        self.up_proj = nn.Linear(rank, output_dim, bias=False)

    def forward(self, x):
        return self.up_proj(self.dropout(self.down_proj(x)))


# LateFusionModel with LoRA added
class FirstLevelLateFusionModelWithLoRA(nn.Module):
    def __init__(self, pretrained_weights_path, device='gpu', **kwargs):
        super().__init__()
        from Model.model_simple_gatedfusion_WithLora_Divya_LoadSingleModlaityWeights import LateFusionModel as BaseLateFusionModel
        self.base_model = BaseLateFusionModel(device=device)

        # Load pretrained weights if provided
        if pretrained_weights_path:
            self._load_pretrained_weights(pretrained_weights_path)

        self.freeze_base_model()  # Freeze the pretrained layers
        self.add_lora_layers()  # Add LoRA layers

    def _load_pretrained_weights(self, weights_path):
        try:
            pretrained_weights = torch.load(weights_path)
            self.base_model.load_state_dict(pretrained_weights)
            print(f"Pretrained weights loaded successfully from {weights_path}")
        except Exception as e:
            print(f"Error loading pretrained weights from {weights_path}: {e}")

    def freeze_base_model(self):
        for param in self.base_model.parameters():
            param.requires_grad = False  # Freeze all pretrained weights

    def add_lora_layers(self):
        lora_targets = []
        for name, module in self.base_model.named_modules():
            if isinstance(module, nn.Linear):  # Identify Linear layers
                lora_targets.append((name, module))

        # Apply LoRA after collecting layers
        for name, module in lora_targets:
            print(f"Adding LoRA to layer: {name}")
            setattr(self.base_model, name, LoRA(module.in_features, module.out_features))

    def forward(self, x):
        return self.base_model(x)


# MeditagRecogTransformer with LoRA added
class MeditagRecogTransformerWithLoRA(nn.Module):
    def __init__(self, pretrained_weights_path, device='gpu', **kwargs):
        super().__init__()
        from Model.model_meditag_only import ActRecogTransformer as BaseMeditagModel
        self.base_model = BaseMeditagModel(device=device)

        # Load pretrained weights if provided
        if pretrained_weights_path:
            self._load_pretrained_weights(pretrained_weights_path)

        self.freeze_base_model()  # Freeze the pretrained layers
        self.add_lora_layers()  # Add LoRA layers

    def _load_pretrained_weights(self, weights_path):
        try:
            pretrained_weights = torch.load(weights_path)
            self.base_model.load_state_dict(pretrained_weights)
            print(f"Pretrained weights loaded successfully from {weights_path}")
        except Exception as e:
            print(f"Error loading pretrained weights from {weights_path}: {e}")

    def freeze_base_model(self):
        for param in self.base_model.parameters():
            param.requires_grad = False  # Freeze all pretrained weights

    def add_lora_layers(self):
        lora_targets = []
        for name, module in self.base_model.named_modules():
            if isinstance(module, nn.Linear):  # Identify Linear layers
                lora_targets.append((name, module))

        # Apply LoRA after collecting layers
        for name, module in lora_targets:
            print(f"Adding LoRA to layer: {name}")
            setattr(self.base_model, name, LoRA(module.in_features, module.out_features))

    def forward(self, x):
        return self.base_model(x)


# Combined Model integrating LateFusion and Meditag models with LoRA
class SecondLevelLateFusionModelWithLoRA(nn.Module):
    def __init__(self, latefusion_weights, meditag_weights, latefusion_out_dim, meditag_out_dim, num_classes, device, lora_rank=8, lora_dropout=0.3):
        super().__init__()
        self.latefusion_model = FirstLevelLateFusionModelWithLoRA(pretrained_weights_path=latefusion_weights, device=device)
        self.meditag_model = MeditagRecogTransformerWithLoRA(pretrained_weights_path=meditag_weights, device=device)

        # # Add LoRA layers for final outputs
        # self.lora_latefusion = LoRA(latefusion_out_dim, latefusion_out_dim, rank=lora_rank, dropout_rate=lora_dropout)
        # self.lora_meditag = LoRA(meditag_out_dim, meditag_out_dim, rank=lora_rank, dropout_rate=lora_dropout)

        # Extract output dimensions from pretrained models
        latefusion_model_out_dim = self.latefusion_model.base_model.class_head[-1].out_features
        meditag_model_out_dim = self.meditag_model.base_model.class_head[-1].out_features

        # # Classification head
        # self.classification_head = nn.Sequential(
        #     nn.LayerNorm(latefusion_out_dim + meditag_out_dim),
        #     nn.Linear(latefusion_out_dim + meditag_out_dim, num_classes)
        # )

        # Classification head
        self.class_head = nn.Sequential(
            nn.LayerNorm(latefusion_model_out_dim + meditag_model_out_dim),
            nn.Linear(latefusion_model_out_dim + meditag_model_out_dim, num_classes)
        )

    def forward(self, inputs):
        # Forward pass through both models
        latefusion_output = self.latefusion_model(inputs)
        meditag_output = self.meditag_model(inputs)

        # # Pass through LoRA layers
        # latefusion_features = self.lora_latefusion(latefusion_output)
        # meditag_features = self.lora_meditag(meditag_output)
        
        # Concatenate features along the feature dimension
        fused_features = torch.cat((latefusion_output, meditag_output), dim=1)
        
        # Pass through the classification head
        x = self.class_head(fused_features)

        # Apply log-softmax for final classification
        return F.log_softmax(x, dim=1)