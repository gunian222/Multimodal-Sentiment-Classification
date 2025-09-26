import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoImageProcessor
from PIL import Image
import numpy as np
import os
import json
from typing import Dict, List, Union, Tuple

from model import SimpleMultimodalModel, MultimodalSentimentModel, MultimodalSentimentConfig

class MultimodalSentimentPredictor:
    """Inference class for multimodal sentiment classification"""

    def __init__(self, model_path: str, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path

        # Load tokenizer and image processor
        self.text_tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(model_path, "text_tokenizer")
        )
        self.image_processor = AutoImageProcessor.from_pretrained(
            os.path.join(model_path, "image_processor")
        )

        # Load model (assuming simple model for this example)
        self.model = SimpleMultimodalModel(
            text_model_name="bert-base-uncased",
            image_model_name="google/vit-base-patch16-224",
            num_labels=3
        )

        # Load model weights
        model_weights = torch.load(
            os.path.join(model_path, "model.pth"),
            map_location=self.device
        )
        self.model.load_state_dict(model_weights)
        self.model.to(self.device)
        self.model.eval()

        # Label mapping
        self.label_names = ['negative', 'neutral', 'positive']

    def preprocess_text(self, text: str, max_length: int = 512) -> Dict[str, torch.Tensor]:
        """Preprocess text input"""
        inputs = self.text_tokenizer(
            text,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': inputs['input_ids'].to(self.device),
            'attention_mask': inputs['attention_mask'].to(self.device)
        }

    def preprocess_image(self, image: Union[str, Image.Image]) -> torch.Tensor:
        """Preprocess image input"""
        if isinstance(image, str):
            if os.path.exists(image):
                image = Image.open(image).convert('RGB')
            else:
                # Create dummy image if path doesn't exist
                image = Image.new('RGB', (224, 224), color='white')
        elif not isinstance(image, Image.Image):
            raise ValueError("Image must be a PIL Image or valid file path")

        inputs = self.image_processor(image, return_tensors='pt')
        return inputs['pixel_values'].to(self.device)

    def predict(
        self,
        text: str,
        image: Union[str, Image.Image],
        return_probabilities: bool = True
    ) -> Dict[str, Union[str, float, List[float]]]:
        """Make prediction on text and image pair"""

        with torch.no_grad():
            # Preprocess inputs
            text_inputs = self.preprocess_text(text)
            pixel_values = self.preprocess_image(image)

            # Forward pass
            outputs = self.model(
                input_ids=text_inputs['input_ids'],
                attention_mask=text_inputs['attention_mask'],
                pixel_values=pixel_values
            )

            logits = outputs['logits']
            probabilities = F.softmax(logits, dim=-1).cpu().numpy()[0]

            # Get prediction
            predicted_class_idx = np.argmax(probabilities)
            predicted_label = self.label_names[predicted_class_idx]
            confidence = probabilities[predicted_class_idx]

            result = {
                'predicted_sentiment': predicted_label,
                'confidence': float(confidence)
            }

            if return_probabilities:
                result['probabilities'] = {
                    label: float(prob)
                    for label, prob in zip(self.label_names, probabilities)
                }

            return result

    def predict_batch(
        self,
        texts: List[str],
        images: List[Union[str, Image.Image]],
        batch_size: int = 16
    ) -> List[Dict[str, Union[str, float, List[float]]]]:
        """Make predictions on batch of text-image pairs"""

        results = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_images = images[i:i + batch_size]

            batch_results = []
            for text, image in zip(batch_texts, batch_images):
                result = self.predict(text, image)
                batch_results.append(result)

            results.extend(batch_results)

        return results

def create_demo_predictions():
    """Create demo predictions with sample data"""

    # Sample texts and dummy image paths
    sample_data = [
        {
            "text": "I absolutely love this product! It exceeded my expectations.",
            "image": "dummy_positive.jpg",
            "expected": "positive"
        },
        {
            "text": "This is the worst purchase I've ever made. Complete waste of money.",
            "image": "dummy_negative.jpg",
            "expected": "negative"
        },
        {
            "text": "It's okay, nothing special. Just average quality.",
            "image": "dummy_neutral.jpg",
            "expected": "neutral"
        },
        {
            "text": "Outstanding quality and excellent customer service!",
            "image": "dummy_positive2.jpg",
            "expected": "positive"
        }
    ]

    return sample_data

def main():
    """Main inference function"""
    model_path = "checkpoints/best_model"

    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please train the model first.")
        print("Run: python train.py")
        return

    # Initialize predictor
    print("Loading model...")
    predictor = MultimodalSentimentPredictor(model_path)

    # Demo predictions
    print("\nRunning demo predictions...")
    sample_data = create_demo_predictions()

    for i, sample in enumerate(sample_data):
        print(f"\n--- Sample {i + 1} ---")
        print(f"Text: {sample['text']}")
        print(f"Expected: {sample['expected']}")

        # Create dummy image for demo
        dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))

        # Make prediction
        result = predictor.predict(sample['text'], dummy_image)

        print(f"Predicted: {result['predicted_sentiment']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print("Probabilities:")
        for label, prob in result['probabilities'].items():
            print(f"  {label}: {prob:.4f}")

    # Interactive mode
    print("\n" + "="*50)
    print("Interactive Mode - Enter your own text (or 'quit' to exit):")

    while True:
        try:
            user_text = input("\nEnter text: ").strip()
            if user_text.lower() in ['quit', 'exit', 'q']:
                break

            if not user_text:
                continue

            # Use dummy image for demo
            dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))

            result = predictor.predict(user_text, dummy_image)

            print(f"\nPredicted sentiment: {result['predicted_sentiment']}")
            print(f"Confidence: {result['confidence']:.4f}")
            print("All probabilities:")
            for label, prob in result['probabilities'].items():
                print(f"  {label}: {prob:.4f}")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")

    print("Goodbye!")

if __name__ == "__main__":
    main()