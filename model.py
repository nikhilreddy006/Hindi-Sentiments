import torch
import torch.nn as nn
from transformers import XLMRobertaModel

class ResidualBiLSTMBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.3):
        super(ResidualBiLSTMBlock, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.projection = nn.Linear(input_dim, hidden_dim * 2)
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        residual = self.projection(x)
        output = lstm_out + residual
        output = self.layer_norm(output)
        output = self.dropout(output)
        return output

class HindiSentimentModel(nn.Module):
    def __init__(
        self,
        num_classes=7,
        xlm_model_name='xlm-roberta-base',
        lstm_hidden_dim=256,
        lstm_num_layers=2,
        dense_hidden_dim=256,
        dropout=0.3,
        freeze_xlm_layers=6
    ):
        super(HindiSentimentModel, self).__init__()
        
        self.xlm_roberta = XLMRobertaModel.from_pretrained(xlm_model_name)
        self.xlm_hidden_size = self.xlm_roberta.config.hidden_size
        
        if freeze_xlm_layers > 0:
            for param in self.xlm_roberta.embeddings.parameters():
                param.requires_grad = False
            for layer_idx in range(min(freeze_xlm_layers, len(self.xlm_roberta.encoder.layer))):
                for param in self.xlm_roberta.encoder.layer[layer_idx].parameters():
                    param.requires_grad = False
        
        self.residual_bilstm = ResidualBiLSTMBlock(
            input_dim=self.xlm_hidden_size,
            hidden_dim=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            dropout=dropout
        )
        
        self.attention = nn.Sequential(
            nn.Linear(lstm_hidden_dim * 2, 1),
            nn.Softmax(dim=1)
        )
        
        self.dense = nn.Sequential(
            nn.Linear(lstm_hidden_dim * 2, dense_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense_hidden_dim, dense_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.classifier = nn.Linear(dense_hidden_dim // 2, num_classes)
    
    def forward(self, input_ids, attention_mask):
        xlm_output = self.xlm_roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        sequence_output = xlm_output.last_hidden_state
        
        lstm_output = self.residual_bilstm(sequence_output)
        
        attention_weights = self.attention(lstm_output)
        weighted_output = torch.sum(attention_weights * lstm_output, dim=1)
        
        dense_output = self.dense(weighted_output)
        
        logits = self.classifier(dense_output)
        
        return logits

def create_model(num_classes, device='cpu', **kwargs):
    model = HindiSentimentModel(num_classes=num_classes, **kwargs)
    model = model.to(device)
    return model
