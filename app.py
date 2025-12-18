import streamlit as st
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import os
import io

from data_preprocessing import (
    load_and_preprocess_data,
    get_tokenizer,
    HindiSentimentDataset,
    TextCleaner
)
from model import create_model, HindiSentimentModel
from training import Trainer, create_data_loaders

st.set_page_config(
    page_title="Hindi Sentiment Analysis",
    page_icon="🎭",
    layout="wide"
)

if 'model' not in st.session_state:
    st.session_state.model = None
if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None
if 'label_mapping' not in st.session_state:
    st.session_state.label_mapping = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = None
if 'val_metrics' not in st.session_state:
    st.session_state.val_metrics = None
if 'device' not in st.session_state:
    st.session_state.device = 'cuda' if torch.cuda.is_available() else 'cpu'

st.title("Hindi Sentiment Analysis Model")
st.markdown("### XLM-RoBERTa + Residual Bi-LSTM Architecture")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Upload", "🔧 Training", "📈 Results", "🔮 Prediction"])

with tab1:
    st.header("Upload Dataset")
    st.markdown("""
    Upload your Hindi sentiment dataset (CSV format). The dataset should contain:
    - A text column with Hindi sentences
    - A label column with emotion/sentiment labels
    
    **Expected emotions:** Joy, Fear, Anger, Sadness, Disgust, Surprise, Neutral
    """)
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            df, label_mapping = load_and_preprocess_data(uploaded_file)
            st.session_state.label_mapping = label_mapping
            
            st.success(f"Dataset loaded successfully! {len(df)} samples found.")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Dataset Preview")
                st.dataframe(df.head(10))
            
            with col2:
                st.subheader("Label Distribution")
                fig, ax = plt.subplots(figsize=(10, 6))
                label_counts = df['label'].value_counts()
                colors = plt.cm.Set3(np.linspace(0, 1, len(label_counts)))
                bars = ax.bar(label_counts.index, label_counts.values, color=colors)
                ax.set_xlabel('Emotion')
                ax.set_ylabel('Count')
                ax.set_title('Distribution of Emotions')
                plt.xticks(rotation=45, ha='right')
                for bar, count in zip(bars, label_counts.values):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           str(count), ha='center', va='bottom', fontsize=10)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            
            st.subheader("Label Mapping")
            mapping_df = pd.DataFrame(list(label_mapping.items()), columns=['Label', 'Encoded'])
            st.dataframe(mapping_df)
            
            st.session_state.processed_df = df
            
        except Exception as e:
            st.error(f"Error loading dataset: {str(e)}")

with tab2:
    st.header("Model Training")
    
    if 'processed_df' not in st.session_state:
        st.warning("Please upload a dataset first in the 'Data Upload' tab.")
    else:
        st.subheader("Training Configuration")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            epochs = st.slider("Number of Epochs", 1, 50, 10)
            batch_size = st.select_slider("Batch Size", options=[8, 16, 32, 64], value=16)
            learning_rate = st.select_slider(
                "Learning Rate",
                options=[1e-5, 2e-5, 3e-5, 5e-5, 1e-4],
                value=2e-5,
                format_func=lambda x: f"{x:.0e}"
            )
        
        with col2:
            max_length = st.slider("Max Sequence Length", 64, 256, 128)
            test_size = st.slider("Validation Split", 0.1, 0.3, 0.2)
            early_stopping_patience = st.slider("Early Stopping Patience", 2, 10, 5)
        
        with col3:
            lstm_hidden_dim = st.select_slider("LSTM Hidden Dim", options=[128, 256, 512], value=256)
            lstm_num_layers = st.select_slider("LSTM Layers", options=[1, 2, 3], value=2)
            dropout = st.slider("Dropout Rate", 0.1, 0.5, 0.3)
        
        use_focal_loss = st.checkbox("Use Focal Loss (better for imbalanced data)", value=True)
        freeze_layers = st.slider("Freeze XLM-RoBERTa Layers", 0, 12, 6)
        
        if st.button("Start Training", type="primary"):
            df = st.session_state.processed_df
            label_mapping = st.session_state.label_mapping
            num_classes = len(label_mapping)
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            metrics_placeholder = st.empty()
            
            status_text.text("Loading tokenizer...")
            tokenizer = get_tokenizer()
            st.session_state.tokenizer = tokenizer
            
            status_text.text("Preparing data...")
            train_df, val_df = train_test_split(
                df, test_size=test_size, stratify=df['label_encoded'], random_state=42
            )
            
            train_dataset = HindiSentimentDataset(
                train_df['text'].tolist(),
                train_df['label_encoded'].tolist(),
                tokenizer,
                max_length
            )
            
            val_dataset = HindiSentimentDataset(
                val_df['text'].tolist(),
                val_df['label_encoded'].tolist(),
                tokenizer,
                max_length
            )
            
            train_loader, val_loader = create_data_loaders(
                train_dataset, val_dataset, batch_size
            )
            
            status_text.text("Creating model...")
            device = st.session_state.device
            model = create_model(
                num_classes=num_classes,
                device=device,
                lstm_hidden_dim=lstm_hidden_dim,
                lstm_num_layers=lstm_num_layers,
                dropout=dropout,
                freeze_xlm_layers=freeze_layers
            )
            
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                learning_rate=learning_rate,
                use_focal_loss=use_focal_loss
            )
            
            epoch_metrics = []
            
            def epoch_callback(epoch, total_epochs, train_loss, train_acc, val_loss, val_acc, f1, lr, time):
                progress = epoch / total_epochs
                progress_bar.progress(progress)
                status_text.text(f"Epoch {epoch}/{total_epochs} - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
                epoch_metrics.append({
                    'Epoch': epoch,
                    'Train Loss': f'{train_loss:.4f}',
                    'Train Acc': f'{train_acc:.4f}',
                    'Val Loss': f'{val_loss:.4f}',
                    'Val Acc': f'{val_acc:.4f}',
                    'F1 Score': f'{f1:.4f}',
                    'LR': f'{lr:.2e}',
                    'Time (s)': f'{time:.1f}'
                })
                metrics_placeholder.dataframe(pd.DataFrame(epoch_metrics), use_container_width=True)
            
            status_text.text("Training started...")
            history = trainer.train(
                epochs=epochs,
                early_stopping_patience=early_stopping_patience,
                epoch_callback=epoch_callback
            )
            
            val_metrics = trainer.evaluate()
            
            st.session_state.model = model
            st.session_state.training_history = history
            st.session_state.val_metrics = val_metrics
            
            progress_bar.progress(1.0)
            status_text.text("Training completed!")
            st.success(f"Training complete! Final Validation Accuracy: {val_metrics['accuracy']:.4f}")

with tab3:
    st.header("Training Results")
    
    if st.session_state.training_history is None:
        st.warning("No training results available. Please train a model first.")
    else:
        history = st.session_state.training_history
        val_metrics = st.session_state.val_metrics
        label_mapping = st.session_state.label_mapping
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{val_metrics['accuracy']:.4f}")
        col2.metric("Precision", f"{val_metrics['precision']:.4f}")
        col3.metric("Recall", f"{val_metrics['recall']:.4f}")
        col4.metric("F1 Score", f"{val_metrics['f1']:.4f}")
        
        st.subheader("Training Curves")
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(10, 6))
            epochs_range = range(1, len(history['train_loss']) + 1)
            ax.plot(epochs_range, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
            ax.plot(epochs_range, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title('Training and Validation Loss')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close()
        
        with col2:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(epochs_range, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
            ax.plot(epochs_range, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Accuracy')
            ax.set_title('Training and Validation Accuracy')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close()
        
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(12, 10))
        conf_matrix = val_metrics['confusion_matrix']
        labels = [k for k, v in sorted(label_mapping.items(), key=lambda x: x[1])]
        sns.heatmap(
            conf_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
        st.subheader("Learning Rate Schedule")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(epochs_range, history['learning_rates'], 'g-', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate over Training')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()

with tab4:
    st.header("Sentiment Prediction")
    
    if 'prediction_text' not in st.session_state:
        st.session_state.prediction_text = ""
    
    if st.session_state.model is None:
        st.warning("Please train a model first before making predictions.")
    else:
        st.subheader("Enter Hindi Text for Analysis")
        
        sample_texts = {
            "-- Select a sample --": "",
            "Joy (आनंद)": "मुझे आज बहुत खुशी हो रही है, सब कुछ बढ़िया चल रहा है",
            "Anger (गुस्सा)": "यह बहुत गलत है, मुझे बहुत गुस्सा आ रहा है",
            "Sadness (दुख)": "आज मेरा मन बहुत उदास है, कुछ भी अच्छा नहीं लग रहा",
            "Fear (डर)": "मुझे इस जगह से बहुत डर लग रहा है",
            "Surprise (आश्चर्य)": "यह देखकर मुझे बहुत आश्चर्य हुआ, यकीन नहीं होता",
            "Disgust (घृणा)": "यह व्यवहार बहुत गंदा और घिनौना है",
            "Neutral (तटस्थ)": "आज मौसम ठीक है और कल बारिश हो सकती है"
        }
        
        st.markdown("**Sample texts for testing:**")
        selected_sample = st.selectbox("Choose a sample:", list(sample_texts.keys()))
        if st.button("Use this sample") and selected_sample != "-- Select a sample --":
            st.session_state.prediction_text = sample_texts[selected_sample]
            st.rerun()
        
        input_text = st.text_area(
            "Enter Hindi text:",
            value=st.session_state.prediction_text,
            height=100,
            placeholder="यहाँ हिंदी में टेक्स्ट लिखें...",
            key="input_text_area"
        )
        
        if st.button("Analyze Sentiment", type="primary"):
            if input_text.strip():
                model = st.session_state.model
                tokenizer = st.session_state.tokenizer
                label_mapping = st.session_state.label_mapping
                device = st.session_state.device
                
                cleaner = TextCleaner()
                cleaned_text = cleaner.clean_text(input_text)
                
                if not cleaned_text:
                    cleaned_text = "खाली"
                
                encoding = tokenizer(
                    cleaned_text,
                    add_special_tokens=True,
                    max_length=128,
                    padding='max_length',
                    truncation=True,
                    return_attention_mask=True,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(device)
                attention_mask = encoding['attention_mask'].to(device)
                
                model.eval()
                with torch.no_grad():
                    outputs = model(input_ids, attention_mask)
                    probabilities = torch.softmax(outputs, dim=1)[0]
                    predicted_class = torch.argmax(probabilities).item()
                
                reverse_mapping = {v: k for k, v in label_mapping.items()}
                predicted_emotion = reverse_mapping[predicted_class]
                confidence = probabilities[predicted_class].item()
                
                st.subheader("Prediction Result")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"### Predicted Emotion: **{predicted_emotion}**")
                    st.markdown(f"### Confidence: **{confidence*100:.2f}%**")
                
                with col2:
                    st.markdown("**All Probabilities:**")
                    prob_df = pd.DataFrame({
                        'Emotion': [reverse_mapping[i] for i in range(len(probabilities))],
                        'Probability': [f"{p.item()*100:.2f}%" for p in probabilities]
                    })
                    st.dataframe(prob_df, use_container_width=True)
                
                fig, ax = plt.subplots(figsize=(10, 5))
                emotions = [reverse_mapping[i] for i in range(len(probabilities))]
                probs = [p.item() for p in probabilities]
                colors = ['green' if i == predicted_class else 'steelblue' for i in range(len(probs))]
                bars = ax.barh(emotions, probs, color=colors)
                ax.set_xlabel('Probability')
                ax.set_title('Emotion Probabilities')
                ax.set_xlim(0, 1)
                for bar, prob in zip(bars, probs):
                    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                           f'{prob*100:.1f}%', va='center')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            else:
                st.warning("Please enter some text to analyze.")

st.sidebar.title("About")
st.sidebar.markdown("""
### Hindi Sentiment Analysis Model

**Architecture:**
- XLM-RoBERTa Embeddings
- Residual Bi-LSTM Block
- Attention Mechanism
- Dense Layers
- Softmax Classification

**Emotions Detected:**
- Joy (आनंद)
- Fear (डर)
- Anger (गुस्सा)
- Sadness (दुख)
- Disgust (घृणा)
- Surprise (आश्चर्य)
- Neutral (तटस्थ)

**Device:** """ + st.session_state.device)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Status")
if st.session_state.model is not None:
    st.sidebar.success("Model is trained and ready!")
    if st.session_state.val_metrics:
        st.sidebar.metric("Best Accuracy", f"{st.session_state.val_metrics['accuracy']:.4f}")
else:
    st.sidebar.warning("No model trained yet")
