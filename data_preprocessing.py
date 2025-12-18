import re
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import XLMRobertaTokenizer

class TextCleaner:
    def __init__(self):
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.english_pattern = re.compile(r'[a-zA-Z]+')
        self.special_chars_pattern = re.compile(r'[^\u0900-\u097F\s।॥0-9]')
        self.whitespace_pattern = re.compile(r'\s+')
    
    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = self.url_pattern.sub('', text)
        text = self.english_pattern.sub('', text)
        text = self.special_chars_pattern.sub(' ', text)
        text = self.whitespace_pattern.sub(' ', text)
        text = text.strip()
        return text

class HindiSentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.cleaner = TextCleaner()
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.cleaner.clean_text(str(self.texts[idx]))
        if not text:
            text = "खाली"
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def load_and_preprocess_data(filepath):
    df = pd.read_csv(filepath)
    
    text_col = None
    label_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if 'text' in col_lower or 'sentence' in col_lower or 'review' in col_lower:
            text_col = col
        if 'label' in col_lower or 'sentiment' in col_lower or 'emotion' in col_lower or 'class' in col_lower:
            label_col = col
    
    if text_col is None:
        text_col = df.columns[0]
    if label_col is None:
        label_col = df.columns[-1]
    
    df = df[[text_col, label_col]].dropna()
    df.columns = ['text', 'label']
    
    unique_labels = df['label'].unique()
    label_mapping = {label: idx for idx, label in enumerate(sorted(unique_labels))}
    df['label_encoded'] = df['label'].map(label_mapping)
    
    return df, label_mapping

def get_tokenizer(model_name='xlm-roberta-base'):
    return XLMRobertaTokenizer.from_pretrained(model_name)
