import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# Define the Fusion Model
class MultiModalFusionModel(nn.Module):
    def __init__(self, meditag_model, skeleton_model, acc_model, num_classes,meditag_out_dim=6, skeleton_out_dim=6, acc_out_dim=6,  device='cpu'):
        """
        Args:
            meditag_model: Pretrained Meditag model.
            skeleton_model: Pretrained Skeleton model.
            acc_model: Pretrained Acceleration model.
            meditag_out_dim: Output dimension of Meditag model.
            skeleton_out_dim: Output dimension of Skeleton model.
            acc_out_dim: Output dimension of Acceleration model.
            num_classes: Number of output classes.
            device: Device to use ('cpu' or 'cuda').
        """
        super().__init__()
        self.meditag_model = meditag_model
        self.skeleton_model = skeleton_model
        self.acc_model = acc_model

        # Freeze the individual modality models
        self._freeze_model(self.meditag_model)
        self._freeze_model(self.skeleton_model)
        self._freeze_model(self.acc_model)

        # Classification head for combined features
        combined_dim = meditag_out_dim + skeleton_out_dim + acc_out_dim
        self.classification_head = nn.Sequential(
            nn.LayerNorm(combined_dim),
            nn.Linear(combined_dim, num_classes)
        )

        self.classification_head = nn.Sequential(
            nn.LayerNorm(18),  # Match the feature dimension
            nn.Linear(18, num_classes)
        )
        self.device = device

    def _freeze_model(self, model):
        """
        Freeze all parameters of a given model.
        """
        for param in model.parameters():
            param.requires_grad = False

    def forward(self, meditag_input, skeleton_input, acc_input):
        """
        Perform forward pass for the fusion model.
        Args:
            meditag_input: Input tensor for Meditag model.
            skeleton_input: Input tensor for Skeleton model.
            acc_input: Input tensor for Acceleration model.
        Returns:
            Logits from the classification head.
        """
        # Extract features from each modality
        meditag_features = self.meditag_model(meditag_input)  # Shape: (B, meditag_out_dim)
        skeleton_features = self.skeleton_model(skeleton_input)  # Shape: (B, skeleton_out_dim)
        acc_features = self.acc_model(acc_input)  # Shape: (B, acc_out_dim)

        print('#'*100,meditag_features.shape,skeleton_features.shape,acc_features.shape)
        # Concatenate features
        combined_features = torch.cat((meditag_features, skeleton_features, acc_features), dim=1)

        # Classification
        return F.log_softmax(self.classification_head(combined_features), dim=1)
