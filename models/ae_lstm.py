# models/ae_lstm.py

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import SEQ_LEN, HIDDEN_DIM, RANDOM_STATE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("[AE] Using device:", device)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LSTMAutoencoder(nn.Module):
    """
    Seq2Seq LSTM Autoencoder:
      - Encoder: LSTM -> final hidden state
      - Decoder: LSTM (hidden_dim) -> Linear -> n_features

    This avoids the "decoder hidden_size=1" collapse and learns richer reconstructions.
    """
    def __init__(self, seq_len: int = SEQ_LEN, n_features: int = 1, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.hidden_dim = hidden_dim

        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        self.decoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        _, (h, c) = self.encoder(x)  # h,c: (1, batch, hidden_dim)

        # Decoder input: zeros (can be replaced with teacher forcing later)
        dec_in = torch.zeros(x.size(0), self.seq_len, self.n_features, device=x.device)

        dec_out, _ = self.decoder(dec_in, (h, c))         # (batch, seq_len, hidden_dim)
        out = self.output_layer(dec_out)                  # (batch, seq_len, n_features)
        return out


def train_ae(
    X_np: np.ndarray,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 32,
    grad_clip: float = 1.0,
    save_path: str | None = None,
    val_split: float = 0.2,
    early_stop_patience: int = 10,
):
    """
    Train LSTM Autoencoder on sequences shaped (N, seq_len, 1).

    Production improvements:
    - Train/val split
    - Early stopping
    - LR scheduler on val loss
    """
    set_seed(RANDOM_STATE)

    model = LSTMAutoencoder().to(device)

    X_all = torch.tensor(X_np, dtype=torch.float32)

    # -------------------------
    # Train/Val split
    # -------------------------
    n = X_all.shape[0]
    idx = np.arange(n)
    np.random.shuffle(idx)

    n_val = int(n * val_split)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    X_train = X_all[train_idx]
    X_val = X_all[val_idx] if n_val > 0 else None

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_train),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    if X_val is not None and len(X_val) > 0:
        val_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_val),
            batch_size=batch_size,
            shuffle=False,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
    else:
        val_loader = None

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        # ---- train ----
        model.train()
        train_loss = 0.0
        n_train = 0

        for (batch_x_cpu,) in train_loader:
            batch_x = batch_x_cpu.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()

            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

            bs = batch_x.size(0)
            train_loss += loss.item() * bs
            n_train += bs

        train_loss = train_loss / max(n_train, 1)

        # ---- val ----
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            n_val_seen = 0
            with torch.no_grad():
                for (batch_x_cpu,) in val_loader:
                    batch_x = batch_x_cpu.to(device, non_blocking=True)
                    recon = model(batch_x)
                    loss = criterion(recon, batch_x)

                    bs = batch_x.size(0)
                    val_loss += loss.item() * bs
                    n_val_seen += bs

            val_loss = val_loss / max(n_val_seen, 1)
            scheduler.step(val_loss)

            # Early stopping tracking
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1

            if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
                print(f"[AE] Epoch {epoch}/{epochs} - Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

            if bad_epochs >= early_stop_patience:
                print(f"[AE] Early stopping at epoch {epoch} (best val={best_val:.6f})")
                break
        else:
            # No val set
            scheduler.step(train_loss)
            if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
                print(f"[AE] Epoch {epoch}/{epochs} - Loss: {train_loss:.6f}")

    # Restore best weights (if we tracked validation)
    if best_state is not None:
        model.load_state_dict(best_state)
        print("[AE] Restored best model weights from validation checkpoint")

    # Save model weights (optional)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"[AE] Saved model weights to: {save_path}")

    return model


def load_ae(save_path: str):
    """
    Load a saved AE model weights file.
    """
    model = LSTMAutoencoder().to(device)
    state = torch.load(save_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def compute_ae_scores(model: nn.Module, X_np: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """
    Reconstruction error per sequence.
    Returns: np array shape (N,)

    Uses batching so it works for larger datasets in production.
    """
    model.eval()
    X = torch.tensor(X_np, dtype=torch.float32)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    scores = []
    with torch.no_grad():
        for (batch_x_cpu,) in loader:
            batch_x = batch_x_cpu.to(device, non_blocking=True)
            recon = model(batch_x)
            mse = torch.mean((batch_x - recon) ** 2, dim=(1, 2))
            scores.append(mse.detach().cpu().numpy())

    return np.concatenate(scores, axis=0)
