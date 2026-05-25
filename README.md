# Tweet Health Mention Classifier

A deep learning project comparing LSTM and Bidirectional LSTM (Bi-LSTM) models for classifying personal health mentions in tweets.

## Overview

This project implements and compares two neural network architectures to classify tweets as either:
- **1**: Personal Health Mentions (PHM) - tweets discussing personal health topics
- **0**: Non-Personal Health Mentions - tweets not related to personal health

The models use embedding layers combined with recurrent neural networks to capture sequential patterns in tweet text.

## Models

### LSTM (Long Short-Term Memory)
- Single-direction LSTM layer (64 units)
- Embedding layer (32-dimensional word embeddings)
- Dropout (0.2) for regularization
- Binary classification output layer

### Bi-LSTM (Bidirectional LSTM)
- Bidirectional LSTM layer (64 units)
- Embedding layer (32-dimensional word embeddings)
- Dropout (0.2) for regularization
- Binary classification output layer

The Bi-LSTM model reads the sequence in both forward and backward directions, allowing it to capture context from both sides of each word.

## Data

- **Training set**: `phm_train.csv` - ~2,000 labeled tweets
- **Test set**: `phm_test.csv` - ~500 labeled tweets

Tweets are preprocessed by:
- Removing URLs
- Converting to lowercase
- Removing English stopwords
- Keeping only alphabetic characters and underscores

## Dataset Statistics

- **Vocabulary size**: ~6,500 unique words
- **Average sequence length**: ~35 tokens
- **Class balance**: Mixed between PHM and non-PHM tweets

## Results

Both models achieve competitive performance on the test set:
- LSTM achieves strong accuracy with single-direction context
- Bi-LSTM improves performance by leveraging bidirectional context

Detailed performance comparisons, training curves, and metrics are visualized in the notebook.

## Usage

### Requirements
- Python 3.7+
- TensorFlow/Keras
- NLTK
- Pandas
- NumPy
- Matplotlib

### Installation

```bash
pip install -r requirements.txt
```

### Running the Project

Open and run the Jupyter notebook:

```bash
jupyter notebook Assignment01.ipynb
```

The notebook guides you through:
1. Data loading and exploration
2. Text preprocessing and tokenization
3. Model architecture definition
4. Training and evaluation
5. Performance comparison and visualization

## Key Findings

- **Preprocessing matters**: Removing stopwords and normalizing text improves model performance
- **Bidirectional context helps**: Bi-LSTM generally outperforms unidirectional LSTM
- **Dropout prevents overfitting**: Regularization is crucial for small datasets
- **Embedding dimension (32)**: Sufficient for this classification task while maintaining computational efficiency

## Project Structure

```
.
├── Assignment01.ipynb      # Main Jupyter notebook with complete analysis
├── phm_train.csv          # Training dataset
├── phm_test.csv           # Test dataset
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Technical Details

- **Optimizer**: Adam
- **Loss function**: Binary crossentropy
- **Batch size**: 128
- **Epochs**: 5
- **Metrics**: Accuracy

## Author

Created as a coursework project for Programming Assignment 01

## License

MIT License - Feel free to use this project for educational purposes
