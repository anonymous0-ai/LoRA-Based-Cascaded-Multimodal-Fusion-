import torch
import torch.nn as nn
from transformers import BertModel

class TextOnlyBert(nn.Module):
    def __init__(self, pretrained_model_name='bert-base-uncased', num_classes=177):
        super(TextOnlyBert, self).__init__()
        self.base_model = BertModel.from_pretrained(pretrained_model_name)
        self.feature_dim = self.base_model.config.hidden_size
        self.classifier = nn.Linear(self.base_model.config.hidden_size, num_classes)

    def forward_features(self, text_inputs):
        outputs = self.base_model(**text_inputs)
        return outputs.last_hidden_state[:, 0, :]

    def forward(self, video_inputs, text_inputs):
        cls_token = self.forward_features(text_inputs)
        return self.classifier(cls_token)
