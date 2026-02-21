import torch
from torch import nn
import numpy as np

class ELM:
    def __init__(self, input_size, hidden_size, input_weight_scale, hidden_bias_scale, activation_function, **kwargs):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.activation_function = activation_function
        self.config = kwargs.get('config')

        self.input_weights = np.random.randn(input_size, hidden_size) * input_weight_scale
        self.biases = np.random.randn(hidden_size) * hidden_bias_scale
        self.output_weights = None

    def _hidden_layer(self, X):
        H = np.dot(X, self.input_weights) + self.biases

        if self.activation_function == "sigmoid":
            H = 1 / (1 + np.exp(-H))
        elif self.activation_function == "relu":
            H = np.maximum(0, H)
        elif self.activation_function == "elu":
            H = np.where(H > 0, H, (np.exp(H) - 1))
        elif self.activation_function == "tanh":
            H = (np.exp(H) - np.exp(-H)) / (np.exp(H) + np.exp(-H))

        return H

    def train(self, train_input, train_target):
        regularization = 1e-3
        H = self._hidden_layer(train_input)

        # Regularized pseudo-inverse (more stable)
        HTH = np.dot(H.T, H)
        HTH += regularization * np.eye(self.hidden_size)
        HTH_inv = np.linalg.pinv(HTH)
        self.output_weights = np.dot(np.dot(HTH_inv, H.T), train_target)

    def predictions(self, X):
        H = self._hidden_layer(X)
        Y = np.dot(H, self.output_weights)
        return Y
        
    def __call__(self, x):
        if isinstance(x, torch.Tensor):
            x_np = x.detach().cpu().numpy()
            if x_np.ndim == 3:
                x_np = x_np.reshape(x_np.shape[0], -1)
            out = self.predictions(x_np)
            return [], torch.from_numpy(out).float()
        else:
            return self.predictions(x)
            
    def to(self, device):
        return self
        
    def eval(self):
        pass
        
    def state_dict(self):
        return {
            'input_weights': self.input_weights,
            'biases': self.biases,
            'output_weights': self.output_weights,
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'activation_function': self.activation_function
        }
        
    def load_state_dict(self, state_dict):
        self.input_weights = state_dict['input_weights']
        self.biases = state_dict['biases']
        self.output_weights = state_dict['output_weights']
        self.input_size = state_dict['input_size']
        self.hidden_size = state_dict['hidden_size']
        self.activation_function = state_dict['activation_function']
