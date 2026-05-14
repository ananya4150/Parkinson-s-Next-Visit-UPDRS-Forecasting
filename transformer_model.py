import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import math
import matplotlib.pyplot as plt

# ==========================================
# 1. Dataset Definition
# ==========================================
import torch
from torch.utils.data import Dataset

class ParkinsonDataset(Dataset):
    def __init__(self, X, y, mask):
        super().__init__()
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.mask = torch.tensor(mask, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.mask[idx]

import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0)]
        return x

class TimeSeriesTransformer(nn.Module):
    def __init__(self, num_vars, d_model=160, nhead=8, num_layers=4, dropout=0.05):
        super().__init__()
        self.d_model = d_model

        self.feature_projection = nn.Linear(num_vars, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        self.attn_pool = nn.Linear(d_model, 1)
        self.norm = nn.LayerNorm(d_model)

        self.regression_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, src, mask):
        x = self.feature_projection(src)

        x = x.transpose(0, 1)
        x = self.pos_encoder(x)
        x = x.transpose(0, 1)

        padding_mask = (mask == 0)

        x = self.transformer_encoder(
            x,
            src_key_padding_mask=padding_mask
        )

        attn_scores = self.attn_pool(x).squeeze(-1)
        attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)

        pooled = (x * attn_weights).sum(dim=1)
        pooled = self.norm(pooled)

        output = self.regression_head(pooled)
        return output
# 3. Execution Functions
# ==========================================
def load_and_split_data(features_path, labels_path):
    print("Loading Numpy Arrays...")
    X = np.load(features_path)
    y = np.load(labels_path)
    
    # --- Inject Delta Features ---
    # Calculate differences between consecutive time steps to explicitly provide progression velocity
    X_delta = np.zeros_like(X)
    X_delta[:, 1:, :] = X[:, 1:, :] - X[:, :-1, :] # Delta = Current - Previous
    
    # Concatenate original features with delta features (Doubles the variable count)
    X = np.concatenate((X, X_delta), axis=2)
    
    print(f"Original Feature Shape with Deltas: {X.shape}")
    print(f"Original Labels Shape:  {y.shape}")
    
    # Chronological Split (No random shuffling)
    # The dataset was sorted chronologically during extraction
    # Taking the first 80% as training naturally keeps the past in training and future in testing
    split_idx = int(len(X) * 0.8)
    
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:], y[split_idx:]
    
    print(f"Train Split: {X_train.shape[0]} samples")
    print(f"Val Split:   {X_val.shape[0]} samples")
    
    return X_train, y_train, X_val, y_val


import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

def load_and_split_data(features_path, labels_path, mask_path):
    print("Loading preprocessed arrays...")
    X = np.load(features_path)
    y = np.load(labels_path)
    mask = np.load(mask_path)

    print("X:", X.shape)
    print("y:", y.shape)
    print("mask:", mask.shape)

    split_idx = int(len(X) * 0.8)

    X_train, y_train, m_train = X[:split_idx], y[:split_idx], mask[:split_idx]
    X_val, y_val, m_val = X[split_idx:], y[split_idx:], mask[split_idx:]

    print(f"Train samples: {len(X_train)}")
    print(f"Val samples:   {len(X_val)}")

    return X_train, y_train, m_train, X_val, y_val, m_val


def train_model():
    X_train, y_train, m_train, X_val, y_val, m_val = load_and_split_data(
        'local_artifacts/data/data_features.npy',
        'local_artifacts/data/data_labels.npy',
        'local_artifacts/data/data_mask.npy'
    )

    train_dataset = ParkinsonDataset(X_train, y_train, m_train)
    val_dataset = ParkinsonDataset(X_val, y_val, m_val)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print("Using device:", device)

    model = TimeSeriesTransformer(num_vars=X_train.shape[2]).to(device)
    criterion = nn.HuberLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    epochs = 100
    best_val_loss = float('inf')
    train_loss_history = []
    val_loss_history = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for batch_X, batch_y, batch_m in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            batch_m = batch_m.to(device)

            optimizer.zero_grad()
            preds = model(batch_X, batch_m)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_X.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y, batch_m in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                batch_m = batch_m.to(device)

                preds = model(batch_X, batch_m)
                loss = criterion(preds, batch_y)
                val_loss += loss.item() * batch_X.size(0)

        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'local_artifacts/models/best_transformer_masked.pth')
        
    print(f"\nBest validation loss: {best_val_loss:.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(train_loss_history, label='Train Loss')
    plt.plot(val_loss_history, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Huber Loss')
    plt.title('Transformer Training with Padding Mask + Time Features + Missing Indicators')
    plt.legend()
    plt.grid(True)
    plt.savefig('docs/assets/plots/loss_plot_masked.png')
    print("Saved loss plot.")
    
def evaluate_model():
    print("\nEvaluating model...")

    # load data again (same split)
    X_train, y_train, m_train, X_val, y_val, m_val = load_and_split_data(
        'local_artifacts/data/data_features.npy',
        'local_artifacts/data/data_labels.npy',
        'local_artifacts/data/data_mask.npy'
    )

    val_dataset = ParkinsonDataset(X_val, y_val, m_val)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

    model = TimeSeriesTransformer(num_vars=X_val.shape[2]).to(device)
    model.load_state_dict(torch.load('local_artifacts/models/best_transformer_masked.pth'))
    model.eval()

    # load scaling stats
    stats = np.load('local_artifacts/data/target_scaler_stats.npz')
    y_mean = float(stats['mean'][0])
    y_std = float(stats['std'][0])

    preds_list, true_list = [], []

    with torch.no_grad():
        for batch_X, batch_y, batch_m in val_loader:
            batch_X = batch_X.to(device)
            batch_m = batch_m.to(device)

            preds = model(batch_X, batch_m).cpu().numpy()
            true = batch_y.cpu().numpy()

            preds_list.append(preds)
            true_list.append(true)

    preds = np.concatenate(preds_list)
    true = np.concatenate(true_list)

    # convert back to original scale
    preds = preds * y_std + y_mean
    true = true * y_std + y_mean

    # metrics
    from sklearn.metrics import mean_absolute_error, r2_score
    mae = mean_absolute_error(true, preds)
    rmse = np.sqrt(((true - preds) ** 2).mean())
    r2 = r2_score(true, preds)

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.3f}")

    # plot
    import matplotlib.pyplot as plt

    plt.scatter(true, preds, alpha=0.3)
    plt.xlabel("True TOTAL_UPDRS")
    plt.ylabel("Predicted TOTAL_UPDRS")
    plt.title("Prediction vs Ground Truth")
    plt.plot([0, 260], [0, 260], 'r--')
    plt.show()

    residuals = preds - true
    plt.figure(figsize=(10,6))
    plt.scatter(true, residuals, alpha=0.3)
    plt.axhline(0, color='red', linestyle='--')
    plt.xlabel("True TOTAL_UPDRS")
    plt.ylabel("Residual (Pred - True)")
    plt.title("Residual Plot")
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10,6))
    plt.hist(residuals, bins=40)
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.title("Residual Distribution")
    plt.grid(True)
    plt.show()

if __name__ == '__main__':
    train_model()
    evaluate_model()

# import numpy as np

# target_stats = np.load('/Users/ananya/Documents/NLP/Project_NLP/target_scaler_stats.npz')
# y_mean = float(target_stats['mean'][0])
# y_std = float(target_stats['std'][0])

# # preds_scaled is model output
# preds_original = preds_scaled * y_std + y_mean
# y_original = y_scaled * y_std + y_mean