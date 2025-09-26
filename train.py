import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoImageProcessor,
    AdamW,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from datetime import datetime

from dataset import MultimodalSentimentDataset, create_sample_dataset
from model import MultimodalSentimentModel, MultimodalSentimentConfig, SimpleMultimodalModel

class MultimodalSentimentTrainer:
    """Trainer class for multimodal sentiment classification"""

    def __init__(
        self,
        model_name: str = "simple",  # "simple" or "advanced"
        text_model_name: str = "bert-base-uncased",
        image_model_name: str = "google/vit-base-patch16-224",
        num_labels: int = 3,
        device: str = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_labels = num_labels

        # Initialize tokenizer and image processor
        self.text_tokenizer = AutoTokenizer.from_pretrained(text_model_name)
        self.image_processor = AutoImageProcessor.from_pretrained(image_model_name)

        # Initialize model
        if model_name == "simple":
            self.model = SimpleMultimodalModel(
                text_model_name=text_model_name,
                image_model_name=image_model_name,
                num_labels=num_labels
            )
        else:
            config = MultimodalSentimentConfig(
                text_model_name=text_model_name,
                image_model_name=image_model_name,
                num_labels=num_labels
            )
            self.model = MultimodalSentimentModel(config)

        self.model.to(self.device)

        # Training history
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': []
        }

    def create_dataloaders(
        self,
        data_path: str,
        batch_size: int = 16,
        max_length: int = 512
    ):
        """Create train and validation dataloaders"""

        train_dataset = MultimodalSentimentDataset(
            data_path=data_path,
            text_tokenizer=self.text_tokenizer,
            image_processor=self.image_processor,
            max_length=max_length,
            split='train'
        )

        val_dataset = MultimodalSentimentDataset(
            data_path=data_path,
            text_tokenizer=self.text_tokenizer,
            image_processor=self.image_processor,
            max_length=max_length,
            split='val'
        )

        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2
        )

        val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2
        )

        return train_dataloader, val_dataloader

    def train_epoch(self, dataloader, optimizer, scheduler=None):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = len(dataloader)

        progress_bar = tqdm(dataloader, desc="Training")

        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            pixel_values = batch['pixel_values'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                labels=labels
            )

            loss = outputs['loss']

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if scheduler:
                scheduler.step()

            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        return total_loss / num_batches

    def evaluate(self, dataloader):
        """Evaluate the model"""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                pixel_values = batch['pixel_values'].to(self.device)
                labels = batch['labels'].to(self.device)

                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    labels=labels
                )

                loss = outputs['loss']
                logits = outputs['logits']

                total_loss += loss.item()

                # Get predictions
                predictions = torch.argmax(logits, dim=-1)
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(dataloader)
        accuracy = accuracy_score(all_labels, all_predictions)

        return avg_loss, accuracy, all_predictions, all_labels

    def train(
        self,
        data_path: str,
        num_epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        warmup_steps: int = 100,
        save_dir: str = "checkpoints"
    ):
        """Complete training loop"""

        print(f"Training on device: {self.device}")

        # Create dataloaders
        train_dataloader, val_dataloader = self.create_dataloaders(
            data_path, batch_size
        )

        # Setup optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)

        total_steps = len(train_dataloader) * num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # Create save directory
        os.makedirs(save_dir, exist_ok=True)

        best_val_accuracy = 0

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Train
            train_loss = self.train_epoch(train_dataloader, optimizer, scheduler)

            # Evaluate
            val_loss, val_accuracy, val_predictions, val_labels = self.evaluate(val_dataloader)

            # Update history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_accuracy'].append(val_accuracy)

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val Accuracy: {val_accuracy:.4f}")

            # Save best model
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                self.save_model(os.path.join(save_dir, "best_model"))
                print(f"New best model saved! Accuracy: {val_accuracy:.4f}")

        # Save final model
        self.save_model(os.path.join(save_dir, "final_model"))

        # Generate and save classification report
        self.generate_evaluation_report(val_predictions, val_labels, save_dir)

        print(f"Training completed! Best validation accuracy: {best_val_accuracy:.4f}")

    def save_model(self, save_path: str):
        """Save model and tokenizers"""
        os.makedirs(save_path, exist_ok=True)

        # Save model
        torch.save(self.model.state_dict(), os.path.join(save_path, "model.pth"))

        # Save tokenizer and image processor
        self.text_tokenizer.save_pretrained(os.path.join(save_path, "text_tokenizer"))
        self.image_processor.save_pretrained(os.path.join(save_path, "image_processor"))

        # Save training history
        with open(os.path.join(save_path, "training_history.json"), 'w') as f:
            json.dump(self.training_history, f, indent=2)

        print(f"Model saved to {save_path}")

    def generate_evaluation_report(self, predictions, labels, save_dir):
        """Generate and save evaluation report"""
        label_names = ['negative', 'neutral', 'positive']

        # Classification report
        report = classification_report(
            labels, predictions,
            target_names=label_names,
            output_dict=True
        )

        # Save report
        with open(os.path.join(save_dir, "classification_report.json"), 'w') as f:
            json.dump(report, f, indent=2)

        # Confusion matrix
        cm = confusion_matrix(labels, predictions)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt='d',
            xticklabels=label_names,
            yticklabels=label_names,
            cmap='Blues'
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=300)
        plt.close()

        # Training curves
        if self.training_history['train_loss']:
            plt.figure(figsize=(12, 4))

            plt.subplot(1, 2, 1)
            plt.plot(self.training_history['train_loss'], label='Train Loss')
            plt.plot(self.training_history['val_loss'], label='Val Loss')
            plt.title('Training and Validation Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()

            plt.subplot(1, 2, 2)
            plt.plot(self.training_history['val_accuracy'], label='Val Accuracy')
            plt.title('Validation Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=300)
            plt.close()

if __name__ == "__main__":
    # Create sample dataset if it doesn't exist
    data_path = "sample_data.csv"
    if not os.path.exists(data_path):
        print("Creating sample dataset...")
        create_sample_dataset(data_path, num_samples=1000)

    # Initialize trainer
    trainer = MultimodalSentimentTrainer(model_name="simple")

    # Train the model
    trainer.train(
        data_path=data_path,
        num_epochs=3,
        batch_size=8,  # Smaller batch size for demo
        learning_rate=2e-5,
        save_dir="checkpoints"
    )