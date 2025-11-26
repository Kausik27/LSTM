

import math
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
def generate_synthetic_multivariate_series(n_steps=4000, n_features=4, random_seed=42):
    
    rng = np.random.RandomState(random_seed)
    t = np.arange(n_steps)

    
    trend = 0.001 * t  # slow linear trend
    seasonal1 = 2.0 * np.sin(2 * np.pi * t / 200)  # longer seasonality
    seasonal2 = 0.5 * np.sin(2 * np.pi * t / 24)   # daily/short seasonality
    noise0 = 0.3 * rng.randn(n_steps)
    f0 = 10 + trend + seasonal1 + seasonal2 + noise0

    # Feature 1: correlated with feature0 (lagged + scaled)
    lag = 3
    f1 = 0.8 * np.roll(f0, lag) + 0.2 * rng.randn(n_steps)
    f1[:lag] = f0[:lag] + 0.2 * rng.randn(lag)  # fix wrap-around

    # Feature 2: independent seasonal + noise
    f2 = 5 + 1.5 * np.sin(2 * np.pi * t / 50 + 0.7) + 0.5 * rng.randn(n_steps)

    # Feature 3: slowly varying random walk
    walk = np.cumsum(0.01 * rng.randn(n_steps))
    f3 = 2 + walk + 0.2 * rng.randn(n_steps)

    data = np.vstack([f0, f1, f2, f3]).T
    assert data.shape == (n_steps, n_features)
    return data

# ---------------------------
# 2) Windowing dataset
# ---------------------------

class TimeSeriesDataset(Dataset):
    def __init__(self, data, input_window=48, pred_horizon=1, target_index=0, scaler=None):
        
        self.input_window = input_window
        self.pred_horizon = pred_horizon
        self.target_index = target_index

        # scale features
        self.scaler = scaler or StandardScaler()
        self.data = self.scaler.fit_transform(data)

        self.X, self.y = self._window(self.data)

    def _window(self, arr):
        n = len(arr)
        X = []
        y = []
        for i in range(n - self.input_window - self.pred_horizon + 1):
            x = arr[i:i + self.input_window]  # shape (input_window, n_features)
            target = arr[i + self.input_window + self.pred_horizon - 1, self.target_index]
            X.append(x)
            y.append(target)
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32).reshape(-1, 1)
        return X, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------------------------
# 3) Models: Baseline LSTM & Attention LSTM
# ---------------------------

class BaselineLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1]  # (batch, hidden_size)
        return self.fc(last_hidden)  # (batch, 1)


class AttentionLSTM(nn.Module):
   

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=dropout)
        # attention: score = v^T tanh(W1 * out_t + W2 * query)
        self.W1 = nn.Linear(hidden_size, hidden_size)
        self.W2 = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)

        # final MLP
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, (h_n, c_n) = self.lstm(x)
        # out: (batch, seq_len, hidden)
        query = h_n[-1].unsqueeze(1)  # (batch, 1, hidden)
        # compute scores
        # W1(out) + W2(query) -> (batch, seq_len, hidden)
        score = self.v(torch.tanh(self.W1(out) + self.W2(query)))  # (batch, seq_len, 1)
        attn_weights = torch.softmax(score, dim=1)  # over seq_len
        # context vector
        context = torch.sum(attn_weights * out, dim=1)  # (batch, hidden)
        # final prediction
        pred = self.fc(context)  # (batch, 1)
        return pred, attn_weights.squeeze(-1)  # (batch, seq_len)


# ---------------------------
# 4) Training & Evaluation helpers
# ---------------------------

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for xb, yb in dataloader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad()
        out = model(xb)
        if isinstance(out, tuple):
            preds = out[0]
        else:
            preds = out
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(dataloader.dataset)


def evaluate_model(model, dataloader, device, scaler=None):
    model.eval()
    preds = []
    trues = []
    attn_list = []  # store attention for attention model
    with torch.no_grad():
        for xb, yb in dataloader:
            xb = xb.to(device)
            yb = yb.to(device)
            out = model(xb)
            if isinstance(out, tuple):
                p, att = out
                attn_list.append(att.cpu().numpy())
            else:
                p = out
            preds.append(p.cpu().numpy())
            trues.append(yb.cpu().numpy())
    preds = np.vstack(preds)  # (N,1)
    trues = np.vstack(trues)
    if scaler is not None:
        # inverse transform only the target column (we scaled all features together)
        # scaler expects 2D, so we must reconstruct full-feature arrays or use scaler.mean/std:
        target_mean = scaler.mean_[0]
        target_scale = scaler.scale_[0]
        preds = preds * target_scale + target_mean
        trues = trues * target_scale + target_mean

    # metrics
    rmse = math.sqrt(np.mean((preds - trues) ** 2))
    mae = np.mean(np.abs(preds - trues))
    # avoid division by zero in MAPE
    denom = np.where(np.abs(trues) < 1e-8, 1e-8, np.abs(trues))
    mape = np.mean(np.abs((preds - trues) / denom)) * 100.0
    attn_arr = None
    if attn_list:
        attn_arr = np.vstack(attn_list)  # (N, seq_len)
    return {'rmse': rmse, 'mae': mae, 'mape': mape}, preds, trues, attn_arr


# ---------------------------
# 5) Putting it all together
# ---------------------------

def main():
    # -----------------------------
    # Config
    # -----------------------------
    SEED = 123
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    n_steps = 3500
    n_features = 4
    input_window = 48
    pred_horizon = 1  # next step
    target_index = 0  # predict feature 0
    batch_size = 64
    hidden_size = 128
    num_layers = 2
    lr = 1e-3
    epochs = 18
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)

    # -----------------------------
    # Data
    # -----------------------------
    raw = generate_synthetic_multivariate_series(n_steps=n_steps, n_features=n_features, random_seed=SEED)
    # create dataset and split (use earlier portion for train/val/test)
    # We'll create dataset from full series, then split indices chronologically (no leakage)
    full_dataset = TimeSeriesDataset(raw, input_window=input_window, pred_horizon=pred_horizon,
                                     target_index=target_index, scaler=StandardScaler())
    X_all, y_all = full_dataset.X, full_dataset.y
    n_total = len(full_dataset)
    # chronological split
    train_end = int(n_total * 0.7)
    val_end = int(n_total * 0.85)

    X_train, y_train = X_all[:train_end], y_all[:train_end]
    X_val, y_val = X_all[train_end:val_end], y_all[train_end:val_end]
    X_test, y_test = X_all[val_end:], y_all[val_end:]

    print("Train/Val/Test sizes:", len(X_train), len(X_val), len(X_test))

    # Dataloaders
    train_ds = torch.utils.data.TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_ds = torch.utils.data.TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
    test_ds = torch.utils.data.TensorDataset(torch.tensor(X_test), torch.tensor(y_test))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # -----------------------------
    # Models
    # -----------------------------
    baseline = BaselineLSTM(input_size=n_features, hidden_size=hidden_size, num_layers=num_layers).to(device)
    att_model = AttentionLSTM(input_size=n_features, hidden_size=hidden_size, num_layers=num_layers).to(device)

    # Loss & optimizers
    criterion = nn.MSELoss()
    opt_base = torch.optim.Adam(baseline.parameters(), lr=lr)
    opt_att = torch.optim.Adam(att_model.parameters(), lr=lr)

    # -----------------------------
    # Train baseline
    # -----------------------------
    print("Training baseline LSTM...")
    best_val = float('inf')
    for ep in range(1, epochs + 1):
        tr_loss = train_epoch(baseline, train_loader, opt_base, criterion, device)
        val_metrics, _, _, _ = evaluate_model(baseline, val_loader, device, scaler=full_dataset.scaler)
        print(f"Epoch {ep:02d} | Train Loss: {tr_loss:.6f} | Val RMSE: {val_metrics['rmse']:.4f} MAE: {val_metrics['mae']:.4f}")
        if val_metrics['rmse'] < best_val:
            best_val = val_metrics['rmse']
            torch.save(baseline.state_dict(), "best_baseline.pth")

    baseline.load_state_dict(torch.load("best_baseline.pth"))

    # -----------------------------
    # Train attention model
    # -----------------------------
    print("\nTraining attention LSTM...")
    best_val = float('inf')
    for ep in range(1, epochs + 1):
        tr_loss = train_epoch(att_model, train_loader, opt_att, criterion, device)
        val_metrics, _, _, _ = evaluate_model(att_model, val_loader, device, scaler=full_dataset.scaler)
        print(f"Epoch {ep:02d} | Train Loss: {tr_loss:.6f} | Val RMSE: {val_metrics['rmse']:.4f} MAE: {val_metrics['mae']:.4f}")
        if val_metrics['rmse'] < best_val:
            best_val = val_metrics['rmse']
            torch.save(att_model.state_dict(), "best_att.pth")

    att_model.load_state_dict(torch.load("best_att.pth"))

    # -----------------------------
    # Evaluate on test set
    # -----------------------------
    base_metrics, base_preds, base_trues, _ = evaluate_model(baseline, test_loader, device, scaler=full_dataset.scaler)
    att_metrics, att_preds, att_trues, att_weights = evaluate_model(att_model, test_loader, device, scaler=full_dataset.scaler)

    print("\nBaseline Test Metrics:", base_metrics)
    print("Attention-LSTM Test Metrics:", att_metrics)

    # -----------------------------
    # Plot sample predictions
    # -----------------------------
    # pick a continuous chunk from test set to visualize: use first 200 points of test predictions
    n_plot = min(200, len(base_preds))
    idx_start = 0
    times = np.arange(n_plot)
    plt.figure(figsize=(12, 5))
    plt.plot(times, base_trues[idx_start:idx_start + n_plot], label='True', linewidth=2)
    plt.plot(times, base_preds[idx_start:idx_start + n_plot], label='Baseline Pred', alpha=0.8)
    plt.plot(times, att_preds[idx_start:idx_start + n_plot], label='Attention Pred', alpha=0.8)
    plt.legend()
    plt.title("True vs Predictions (first test block)")
    plt.xlabel("sample (test index)")
    plt.ylabel("target value")
    plt.show()

    # -----------------------------
    # Visualize attention for a few test examples
    # -----------------------------
    if att_weights is not None:
        # att_weights shape (N_test, seq_len)
        # pick a single sample index to visualize attention over time steps
        sample_idx = 5 if att_weights.shape[0] > 5 else 0
        att_sample = att_weights[sample_idx]  # (seq_len,)
        seq_len = att_sample.shape[-1]
        plt.figure(figsize=(10, 3))
        plt.bar(np.arange(seq_len), att_sample)
        plt.title("Attention weights over input time steps (one test sample)")
        plt.xlabel("time step (0 = oldest, seq_len-1 = most recent)")
        plt.ylabel("attention weight")
        plt.show()

        # heatmap for first 20 test samples
        n_heat = min(20, att_weights.shape[0])
        plt.figure(figsize=(10, 6))
        plt.imshow(att_weights[:n_heat, :], aspect='auto', interpolation='nearest')
        plt.colorbar()
        plt.title("Attention heatmap (first axis=test sample, second axis=time step)")
        plt.xlabel("time step (0 oldest)")
        plt.ylabel("test sample index")
        plt.show()

    # -----------------------------
    # Save predictions and metrics to CSV for submission
    # -----------------------------
    out_df = pd.DataFrame({
        'true': base_trues.flatten(),
        'pred_baseline': base_preds.flatten(),
        'pred_att': att_preds.flatten()
    })
    out_df.to_csv("test_predictions.csv", index=False)
    print("Saved test_predictions.csv")

if __name__ == "__main__":
    main()
