"""The three literal architectures specified in Lab 3."""
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 10))

    def forward(self, x):
        return self.net(x)


class AttentionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_projection = nn.Linear(49, 64)
        layer = nn.TransformerEncoderLayer(d_model=64, nhead=4,
                dim_feedforward=128, dropout=0.1, activation="relu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2,
                                             enable_nested_tensor=False)
        self.classifier = nn.Linear(64, 10)
        # Encoder clones start with identical values in PyTorch; initialise each
        # Linear/LayerNorm and MHA projection independently, reproducibly.
        for module in self.encoder.modules():
            if isinstance(module, nn.Linear):
                module.reset_parameters()
            elif isinstance(module, nn.LayerNorm):
                module.reset_parameters()
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                nn.init.zeros_(module.in_proj_bias)

    def forward(self, x):
        # [B,1,28,28] -> [B,4,4,1,7,7] -> [B,16,49].
        patches = x.unfold(2, 7, 7).unfold(3, 7, 7)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], 16, 49)
        # No positional embedding is specified in the handout. Consequently
        # mean pooling makes this exact architecture invariant to patch order.
        tokens = self.patch_projection(patches)
        return self.classifier(self.encoder(tokens).mean(dim=1))


def build_model(name):
    return {"mlp": MLP, "cnn": CNN, "attention": AttentionClassifier}[name]()
