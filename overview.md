# Hindi Sentiment Analysis Model

## Overview
A deep learning model for Hindi language sentiment/emotion analysis using a hybrid architecture combining XLM-RoBERTa embeddings with Residual Bi-LSTM blocks.

## Architecture
Based on the provided architecture diagram:
1. **Input Layer**: Hindi text input
2. **Pre-processing Layer**: 
   - Text cleaning (removes English characters, URLs)
   - XLM Tokenizer (SentencePiece)
3. **Hybrid Model Architecture**:
   - XLM-RoBERTa Embedding layer
   - Residual Bi-LSTM Block with residual connections
   - Dense layers
4. **Output Layer**: Softmax activation for 7 emotion classes

## Emotion Classes
- Joy (आनंद)
- Fear (डर)
- Anger (गुस्सा)
- Sadness (दुख)
- Disgust (घृणा)
- Surprise (आश्चर्य)
- Neutral (तटस्थ)

## Project Structure
- `app.py` - Main Streamlit application with 4 tabs (Data Upload, Training, Results, Prediction)
- `data_preprocessing.py` - Text cleaning and dataset preparation
- `model.py` - HindiSentimentModel with XLM-RoBERTa + Residual Bi-LSTM architecture
- `training.py` - Training pipeline with Focal Loss, early stopping, and learning rate scheduling

## Features
- Upload CSV dataset with Hindi text and labels
- Configurable training parameters (epochs, batch size, learning rate, etc.)
- Real-time training progress with metrics
- Training curves visualization (loss, accuracy)
- Confusion matrix display
- Interactive prediction interface with confidence scores

## Dataset
Expected from Kaggle: https://www.kaggle.com/datasets/praths71018/hindi-sentiment-dataset
User needs to download and upload the CSV file through the interface.

## Running the Application
```bash
streamlit run app.py --server.port 5000
```

## Recent Changes
- December 18, 2025: Initial implementation of the complete sentiment analysis system
