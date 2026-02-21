import torch
from torch import nn
import numpy as np

class PILSTM(nn.Module):
    def __init__(self, in_channels, config):
        super(PILSTM, self).__init__()
        self.config = config
        self.lstm_neurons = getattr(config, 'lstm_neurons', 50)
        self.dense_neurons = getattr(config, 'dense_neurons', 50)
        self.loss_ratio = getattr(config, 'loss_ratio', 0.5)
        
        self.lstm = nn.LSTM(input_size=in_channels, hidden_size=self.lstm_neurons, batch_first=True)
        self.dense1 = nn.Linear(self.lstm_neurons, self.dense_neurons)
        self.dense2 = nn.Linear(self.dense_neurons, self.dense_neurons // 2)
        self.q_output = nn.Linear(self.dense_neurons // 2, 1)
        self.activation = nn.ReLU()
        
        self.input_scaler = getattr(config, 'input_scaler', None)
        self.target_scaler = getattr(config, 'target_scaler', None)

    def forward(self, x):
        # x: (batch, 1, seq_len) -> (batch, seq_len, 1)
        x = x.permute(0, 2, 1)
        
        out, _ = self.lstm(x)
        # Take last time step
        out = out[:, -1, :]
        out = self.dense1(out)
        out = self.activation(out)
        out = self.dense2(out)
        out = self.activation(out)
        out = self.q_output(out)
        
        if self.config.task_type == 'regression':
            out = out.squeeze()
            
        return [], out