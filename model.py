import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoTokenizer,
    AutoImageProcessor,
    PreTrainedModel,
    PretrainedConfig
)
from typing import Optional, Dict, Any

class MultimodalSentimentConfig(PretrainedConfig):
    """Configuration for multimodal sentiment classifier"""

    model_type = "multimodal_sentiment"

    def __init__(
        self,
        text_model_name: str = "bert-base-uncased",
        image_model_name: str = "google/vit-base-patch16-224",
        num_labels: int = 3,
        hidden_dim: int = 768,
        fusion_dropout: float = 0.1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.text_model_name = text_model_name
        self.image_model_name = image_model_name
        self.num_labels = num_labels
        self.hidden_dim = hidden_dim
        self.fusion_dropout = fusion_dropout

class MultimodalSentimentModel(PreTrainedModel):
    """Multimodal sentiment classification model combining text and image features"""

    config_class = MultimodalSentimentConfig

    def __init__(self, config: MultimodalSentimentConfig):
        super().__init__(config)
        self.config = config

        # Text encoder (BERT)
        self.text_encoder = AutoModel.from_pretrained(config.text_model_name)

        # Image encoder (ViT)
        self.image_encoder = AutoModel.from_pretrained(config.image_model_name)

        # Get feature dimensions
        text_dim = self.text_encoder.config.hidden_size
        image_dim = self.image_encoder.config.hidden_size

        # Fusion layers
        self.text_projection = nn.Linear(text_dim, config.hidden_dim)
        self.image_projection = nn.Linear(image_dim, config.hidden_dim)

        # Attention mechanism for fusion
        self.attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=8,
            dropout=config.fusion_dropout,
            batch_first=True
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(config.fusion_dropout),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.fusion_dropout),
            nn.Linear(config.hidden_dim, config.num_labels)
        )

        # Initialize weights
        self.init_weights()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:

        # Encode text
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features = text_outputs.last_hidden_state[:, 0]  # CLS token
        text_features = self.text_projection(text_features)

        # Encode image
        image_outputs = self.image_encoder(pixel_values=pixel_values)
        image_features = image_outputs.last_hidden_state[:, 0]  # CLS token
        image_features = self.image_projection(image_features)

        # Create sequence for attention: [text_features, image_features]
        batch_size = text_features.size(0)
        multimodal_sequence = torch.stack([text_features, image_features], dim=1)  # (batch, 2, hidden_dim)

        # Apply self-attention for fusion
        attended_features, attention_weights = self.attention(
            multimodal_sequence, multimodal_sequence, multimodal_sequence
        )

        # Concatenate attended features
        fused_features = attended_features.view(batch_size, -1)  # (batch, hidden_dim * 2)

        # Classification
        logits = self.classifier(fused_features)

        outputs = {
            'logits': logits,
            'text_features': text_features,
            'image_features': image_features,
            'attention_weights': attention_weights
        }

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.config.num_labels), labels.view(-1))
            outputs['loss'] = loss

        return outputs

class SimpleMultimodalModel(nn.Module):
    """Simplified multimodal model for quick prototyping"""

    def __init__(
        self,
        text_model_name: str = "bert-base-uncased",
        image_model_name: str = "google/vit-base-patch16-224",
        num_labels: int = 3,
        hidden_dim: int = 512
    ):
        super().__init__()

        # Text encoder
        self.text_encoder = AutoModel.from_pretrained(text_model_name)

        # Image encoder
        self.image_encoder = AutoModel.from_pretrained(image_model_name)

        # Get dimensions
        text_dim = self.text_encoder.config.hidden_size
        image_dim = self.image_encoder.config.hidden_size

        # Simple fusion: concatenation + MLP
        self.fusion_layer = nn.Sequential(
            nn.Linear(text_dim + image_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_labels)
        )

    def forward(self, input_ids, attention_mask, pixel_values, labels=None):
        # Encode text
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features = text_outputs.pooler_output

        # Encode image
        image_outputs = self.image_encoder(pixel_values=pixel_values)
        image_features = image_outputs.pooler_output

        # Fuse features
        combined_features = torch.cat([text_features, image_features], dim=-1)
        logits = self.fusion_layer(combined_features)

        outputs = {'logits': logits}

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
            outputs['loss'] = loss

        return outputs