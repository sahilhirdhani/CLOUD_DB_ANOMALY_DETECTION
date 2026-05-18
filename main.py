import random
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_sequences(data: np.ndarray, labels: np.ndarray | None, seq_length: int):
    xs = []
    ys = []
    for i in range(len(data) - seq_length + 1):
        xs.append(data[i:(i + seq_length)])
        if labels is not None:
            ys.append(labels[i + seq_length - 1])
    return np.array(xs), (np.array(ys) if labels is not None else None)


def point_adjust_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    adjusted = y_pred.copy()
    true_indices = np.where(y_true == 1)[0]
    if len(true_indices) == 0:
        return adjusted

    start = true_indices[0]
    prev = true_indices[0]
    for idx in true_indices[1:]:
        if idx != prev + 1:
            segment = np.arange(start, prev + 1)
            if np.any(y_pred[segment] == 1):
                adjusted[segment] = 1
            start = idx
        prev = idx

    segment = np.arange(start, prev + 1)
    if np.any(y_pred[segment] == 1):
        adjusted[segment] = 1

    return adjusted


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average='binary',
        zero_division=0,
    )
    accuracy = accuracy_score(y_true, y_pred)
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
    }


class VAE(nn.Module):
    def __init__(self, seq_length: int, num_features: int, latent_dim: int = 24):
        super().__init__()
        self.seq_length = seq_length
        self.num_features = num_features
        input_dim = seq_length * num_features

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        x_flat = x.view(x.size(0), -1)
        mu, logvar = self.encode(x_flat)
        z = self.reparameterize(mu, logvar)
        recon_flat = self.decode(z)
        recon = recon_flat.view(x.size(0), self.seq_length, self.num_features)
        return recon, mu, logvar


def vae_loss(recon, x, mu, logvar, kld_weight: float = 1e-3):
    # SmoothL1 is more robust to large transient spikes than pure MSE.
    recon_loss = nn.functional.smooth_l1_loss(recon, x, reduction='mean')
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kld_weight * kld


def reconstruction_errors(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in loader:
            xb = batch[0].to(device)
            recon, _, _ = model(xb)
            err = nn.functional.mse_loss(recon, xb, reduction='none').sum(dim=(1, 2)).cpu().numpy()
            errors.extend(err.tolist())
    return np.array(errors)


def train_model(model: nn.Module, train_loader: DataLoader, device: torch.device, epochs: int = 20):
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    model.train()
    for epoch in range(epochs):
        losses = []
        for batch in train_loader:
            xb = batch[0].to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(xb)
            loss = vae_loss(recon, xb, mu, logvar)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        print(f"Epoch {epoch + 1:02d}/{epochs} loss: {np.mean(losses):.6f}")


def main() -> None:
    seed_everything(42)

    print("Loading multivariate Server Machine Dataset (38 metrics)...")
    df_train = pd.read_csv('train.txt', header=None)
    df_test = pd.read_csv('test.txt', header=None)
    labels = pd.read_csv('label.txt', header=None)[0].values.astype(int)

    values_train = df_train.values
    values_test = df_test.values
    num_features = values_train.shape[1]

    if len(labels) != len(values_test):
        raise ValueError("Length mismatch: label.txt must match test.txt rows.")

    print(f"Features: {num_features}, Train rows: {len(values_train)}, Test rows: {len(values_test)}")

    scaler = RobustScaler()
    scaled_train = scaler.fit_transform(values_train)
    scaled_test = scaler.transform(values_test)

    seq_length = 12
    X_train_all, _ = create_sequences(scaled_train, None, seq_length)
    X_test_all, y_test_all = create_sequences(scaled_test, labels, seq_length)

    # Train/calibration split from normal data.
    train_split = int(0.9 * len(X_train_all))
    X_train = X_train_all[:train_split]
    X_calib = X_train_all[train_split:]

    # Stratified validation/test split so threshold tuning sees both classes.
    X_val, X_holdout, y_val, y_holdout = train_test_split(
        X_test_all,
        y_test_all,
        test_size=0.6,
        random_state=42,
        stratify=y_test_all,
    )

    print(
        f"Sequence split -> train: {len(X_train)}, calib: {len(X_calib)}, "
        f"val: {len(X_val)}, holdout_test: {len(X_holdout)}"
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = VAE(seq_length, num_features).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32)),
        batch_size=128,
        shuffle=True,
    )
    calib_loader = DataLoader(
        TensorDataset(torch.tensor(X_calib, dtype=torch.float32)),
        batch_size=256,
        shuffle=False,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32)),
        batch_size=256,
        shuffle=False,
    )
    all_test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test_all, dtype=torch.float32)),
        batch_size=256,
        shuffle=False,
    )

    print("Training improved VAE model...")
    train_model(model, train_loader, device=device, epochs=20)

    calib_errors = reconstruction_errors(model, calib_loader, device)
    val_errors = reconstruction_errors(model, val_loader, device)

    candidate_thresholds = np.unique(
        np.concatenate(
            [
                np.percentile(calib_errors, np.linspace(85, 99.9, 80)),
                np.percentile(val_errors, np.linspace(60, 99, 40)),
            ]
        )
    )

    best_threshold = float(candidate_thresholds[0])
    best_val_metrics = {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': -1.0}

    for threshold in candidate_thresholds:
        val_pred_raw = (val_errors > threshold).astype(int)
        val_pred_adjusted = point_adjust_predictions(y_val, val_pred_raw)
        metrics = compute_metrics(y_val, val_pred_adjusted)
        if metrics['f1'] > best_val_metrics['f1']:
            best_val_metrics = metrics
            best_threshold = float(threshold)

    print("\nValidation metrics after threshold tuning (point-adjusted):")
    print(
        f"Accuracy={best_val_metrics['accuracy']:.4f} "
        f"Precision={best_val_metrics['precision']:.4f} "
        f"Recall={best_val_metrics['recall']:.4f} "
        f"F1={best_val_metrics['f1']:.4f}"
    )
    print(f"Selected threshold: {best_threshold:.4f}")

    holdout_loader = DataLoader(
        TensorDataset(torch.tensor(X_holdout, dtype=torch.float32)),
        batch_size=256,
        shuffle=False,
    )
    holdout_errors = reconstruction_errors(model, holdout_loader, device)
    holdout_pred_raw = (holdout_errors > best_threshold).astype(int)
    holdout_pred_adjusted = point_adjust_predictions(y_holdout, holdout_pred_raw)
    holdout_metrics = compute_metrics(y_holdout, holdout_pred_adjusted)

    print("\nFinal holdout test metrics (point-adjusted):")
    print(
        f"Accuracy={holdout_metrics['accuracy']:.4f} "
        f"Precision={holdout_metrics['precision']:.4f} "
        f"Recall={holdout_metrics['recall']:.4f} "
        f"F1={holdout_metrics['f1']:.4f}"
    )

    all_errors = reconstruction_errors(model, all_test_loader, device)
    all_pred_raw = (all_errors > best_threshold).astype(int)
    cpu_values = [x[-1][0] for x in X_test_all]

    results_df = pd.DataFrame(
        {
            'index': np.arange(len(X_test_all)),
            'cpu_value': cpu_values,
            'recon_error': all_errors,
            'threshold': np.full(len(X_test_all), best_threshold),
            'is_anomaly': all_pred_raw.astype(bool),
            'true_anomaly': y_test_all.astype(bool),
            'split': np.full(len(X_test_all), 'all_test'),
        }
    )

    results_df.to_csv('multivariate_results.csv', index=False)
    print("Results saved to multivariate_results.csv")


if __name__ == '__main__':
    main()
