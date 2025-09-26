import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModel,
    AutoImageProcessor, AutoModelForImageClassification
)
from PIL import Image
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import os

class MultimodalSentimentDataset(Dataset):
    """Dataset for multimodal sentiment classification with text and images"""

    def __init__(
        self,
        data_path: str,
        text_tokenizer,
        image_processor,
        max_length: int = 512,
        split: str = 'train'
    ):
        self.data = pd.read_csv(data_path)
        self.text_tokenizer = text_tokenizer
        self.image_processor = image_processor
        self.max_length = max_length

        # Filter by split if column exists
        if 'split' in self.data.columns:
            self.data = self.data[self.data['split'] == split]

        # Map sentiment labels to integers
        self.label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
        if 'sentiment' in self.data.columns:
            self.data['label'] = self.data['sentiment'].map(self.label_map)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # Process text
        text = str(row.get('text', ''))
        text_inputs = self.text_tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Process image
        image_path = row.get('image_path', '')
        if os.path.exists(image_path):
            try:
                image = Image.open(image_path).convert('RGB')
                image_inputs = self.image_processor(image, return_tensors='pt')
            except Exception as e:
                # Create dummy image if loading fails
                image = Image.new('RGB', (224, 224), color='white')
                image_inputs = self.image_processor(image, return_tensors='pt')
        else:
            # Create dummy image if path doesn't exist
            image = Image.new('RGB', (224, 224), color='white')
            image_inputs = self.image_processor(image, return_tensors='pt')

        # Get label
        label = row.get('label', 0)  # Default to 0 if no label

        return {
            'input_ids': text_inputs['input_ids'].squeeze(0),
            'attention_mask': text_inputs['attention_mask'].squeeze(0),
            'pixel_values': image_inputs['pixel_values'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def create_sample_dataset(output_path: str, num_samples: int = 1000):
    """Create a sample dataset for demonstration"""
    import random

    sentiments = ['positive', 'negative', 'neutral']
    texts = [
        "I love this product! It's amazing!",
        "This is terrible. I hate it.",
        "It's okay, nothing special.",
        "Absolutely fantastic experience!",
        "Worst purchase ever.",
        "Pretty average, as expected.",
        "Outstanding quality and service!",
        "Complete waste of money.",
        "Decent but could be better.",
        "Excellent value for money!"
    ]

    data = []
    for i in range(num_samples):
        sentiment = random.choice(sentiments)
        text = random.choice(texts)
        # For demo purposes, we'll use dummy image paths
        image_path = f"dummy_image_{i}.jpg"
        split = random.choice(['train', 'val', 'test']) if i < num_samples * 0.8 else 'test'

        data.append({
            'text': text,
            'sentiment': sentiment,
            'image_path': image_path,
            'split': split
        })

    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Sample dataset created at {output_path}")
    return df