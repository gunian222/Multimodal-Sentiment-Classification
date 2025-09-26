# Multimodal Sentiment Classification

A complete multimodal sentiment classification project using Hugging Face transformers that combines text and image features for sentiment analysis.

## Features

- **Multimodal Architecture**: Combines BERT for text encoding and Vision Transformer (ViT) for image encoding
- **Two Model Variants**: Simple concatenation-based fusion and advanced attention-based fusion
- **Complete Pipeline**: Data loading, training, evaluation, and inference
- **Hugging Face Integration**: Uses pre-trained models from Hugging Face Hub
- **Evaluation Metrics**: Comprehensive evaluation with accuracy, classification reports, and confusion matrices

## Project Structure

```
multimodal_sentiment/
├── dataset.py          # Data loading and preprocessing
├── model.py           # Model architectures
├── train.py           # Training script
├── inference.py       # Inference and prediction
├── requirements.txt   # Dependencies
└── README.md         # This file
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Training

Run the training script to train the model:

```bash
python train.py
```

This will:
- Create a sample dataset if none exists
- Train the multimodal sentiment classifier
- Save the best model to `checkpoints/best_model/`
- Generate evaluation reports and visualizations

### 2. Inference

After training, use the model for predictions:

```bash
python inference.py
```

This provides:
- Demo predictions on sample data
- Interactive mode for custom text input
- Confidence scores and probability distributions

## Model Architecture

### Simple Model
- Text: BERT-base-uncased → pooler output
- Image: ViT-base-patch16-224 → pooler output
- Fusion: Concatenation + MLP classifier

### Advanced Model (Optional)
- Text: BERT-base-uncased → CLS token features
- Image: ViT-base-patch16-224 → CLS token features
- Fusion: Multi-head attention mechanism
- Classification: MLP with dropout

## Dataset Format

The expected CSV format:
```csv
text,sentiment,image_path,split
"I love this product!",positive,/path/to/image1.jpg,train
"This is terrible",negative,/path/to/image2.jpg,val
```

Required columns:
- `text`: Text content for sentiment analysis
- `sentiment`: Label (positive/negative/neutral)
- `image_path`: Path to associated image
- `split`: Data split (train/val/test)

## Customization

### Using Your Own Dataset

1. Prepare your data in the required CSV format
2. Update the `data_path` in `train.py`:
```python
trainer.train(data_path="your_dataset.csv", ...)
```

### Using Different Models

Modify the model names in the trainer initialization:
```python
trainer = MultimodalSentimentTrainer(
    text_model_name="distilbert-base-uncased",  # Smaller, faster
    image_model_name="google/vit-small-patch16-224",  # Smaller ViT
    model_name="simple"  # or "advanced"
)
```

### Training Parameters

Adjust training parameters:
```python
trainer.train(
    data_path=data_path,
    num_epochs=5,
    batch_size=16,
    learning_rate=3e-5,
    save_dir="my_checkpoints"
)
```

## Evaluation

After training, you'll find:
- `classification_report.json`: Detailed metrics per class
- `confusion_matrix.png`: Visual confusion matrix
- `training_curves.png`: Loss and accuracy curves
- `training_history.json`: Raw training metrics

## Hardware Requirements

- **Minimum**: 8GB RAM, CPU-only training possible
- **Recommended**: 16GB+ RAM, NVIDIA GPU with 8GB+ VRAM
- **Batch Size**: Adjust based on available memory (default: 8-16)

## Performance Tips

1. **Reduce Model Size**: Use distilbert and vit-small variants
2. **Batch Size**: Start small (4-8) and increase if memory allows
3. **Gradient Accumulation**: Implement if you need larger effective batch sizes
4. **Mixed Precision**: Add `torch.cuda.amp` for faster training

## Example Output

```
Predicted sentiment: positive
Confidence: 0.8924
All probabilities:
  negative: 0.0513
  neutral: 0.0563
  positive: 0.8924
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

MIT License - see LICENSE file for details.