"""
Quantum Autoencoder (QAE) Based Model for Time Series Prediction
================================================================
Based on: "Quantum Auto Encoder Based Model for Time Series Prediction"
          Rakesh Achutha, Vignesh Sivaraman — IIT (BHU), Varanasi

Architecture:
  - Quantum Autoencoder (QAE): pretrained encoder that compresses
    n qubits → l latent qubits (freeing f = n - l qubits)
  - Angle Embedding: encodes new time-step features into freed qubits
  - Variational Quantum Circuit (VQC): models temporal function f(·)

Usage:
  Edit CONFIG at the top, then: python qae_timeseries.py
"""

import os
import math
import time
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

# ──────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION  (edit here to change architecture / training settings)
# ──────────────────────────────────────────────────────────────────────────────

CONFIG = {
    # ── Qubit layout ────────────────────────────────────────────────────────
    "n_total_qubits": 6,        # total qubits in the system  (n = f + l)
    "n_latent_qubits": 3,       # l  — qubits kept after compression
    # n_free_qubits = n_total - n_latent  (computed automatically)

    # ── Data ────────────────────────────────────────────────────────────────
    "train_csv": "datasets/train_weather.csv",
    "test_csv":  "datasets/test_weather.csv",
    "target_col": "Wind Speed",   # column to forecast
    "feature_cols": None,                  # None → use all numeric columns
    "lookback": 7,                         # p  — processor cells / past steps
    "days_per_cell": 1,                    # aggregate days per processor cell
                                           #   (paper found 2-day best for S&P)

    # ── QAE pre-training ────────────────────────────────────────────────────
    "qae_epochs":       3,
    "qae_lr":           0.01,
    "qae_batch_size":   32,
    "qae_weight_save_interval": 1,        # save checkpoint every N epochs

    # ── VQC / full model training ────────────────────────────────────────────
    "vqc_layers":       2,                 # number of VQC ansatz layers
    "vqc_epochs":       2,
    "vqc_lr":           0.01,
    "vqc_batch_size":   32,
    "vqc_weight_save_interval": 10,

    # ── Quantum Dependency Ratio ─────────────────────────────────────────────
    # r = n_latent / n_free  — controls long-term vs short-term balance
    # Set None to derive automatically from qubit split, or override manually.
    "qdr_override": None,

    # ── I/O ─────────────────────────────────────────────────────────────────
    "checkpoint_dir":None,
    "predictions_dir":None,
    "device":           "default.qubit",   # PennyLane device

    # ── Misc ─────────────────────────────────────────────────────────────────
    "seed":           42,
    "log_level":      "INFO",
}

# ──────────────────────────────────────────────────────────────────────────────
#  LOGGING
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
    level=getattr(logging, CONFIG["log_level"]),
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  UTILITY HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_checkpoint(state: dict, path: Path):
    torch.save(state, path)
    log.info(f"  ✔ checkpoint saved → {path}")


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu")


# ──────────────────────────────────────────────────────────────────────────────
#  DATA LOADING & PREPROCESSING
# ──────────────────────────────────────────────────────────────────────────────

class TimeSeriesDataset(Dataset):
    """
    Sliding-window dataset.

    Parameters
    ----------
    sequences : np.ndarray  shape (N, lookback, n_features)
    targets   : np.ndarray  shape (N,)
    """
    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.X = torch.tensor(sequences, dtype=torch.float32)
        self.y = torch.tensor(targets,   dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_data(
    train_csv: str,
    test_csv: str,
    target_col: str,
    feature_cols: list,
    lookback: int,
    days_per_cell: int = 1,
) -> tuple:
    """
    Load CSVs, scale features, build sliding-window samples.

    Returns
    -------
    train_dataset, test_dataset, scaler_target, n_features
    """
    df_train = pd.read_csv(train_csv)
    df_test  = pd.read_csv(test_csv)

    if feature_cols is None:
        feature_cols = df_train.select_dtypes(include=[np.number]).columns.tolist()
        if target_col not in feature_cols:
            feature_cols.append(target_col)

    df_train = df_train[feature_cols].dropna()
    df_test  = df_test[feature_cols].dropna()

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(df_train.values)
    test_scaled  = scaler.transform(df_test.values)

    target_idx = feature_cols.index(target_col)
    scaler_target = MinMaxScaler()
    scaler_target.fit(df_train[[target_col]].values)

    def make_windows(arr, lookback, days_per_cell, target_idx):
        """
        If days_per_cell > 1 we aggregate (average) consecutive days
        before building windows, following the paper's multi-day grouping.
        """
        if days_per_cell > 1:
            # trim to multiple of days_per_cell then reshape-average
            n = (len(arr) // days_per_cell) * days_per_cell
            arr = arr[:n].reshape(-1, days_per_cell, arr.shape[1]).mean(axis=1)

        X, y = [], []
        for i in range(len(arr) - lookback):
            X.append(arr[i : i + lookback])
            y.append(arr[i + lookback, target_idx])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    X_train, y_train = make_windows(train_scaled, lookback, days_per_cell, target_idx)
    X_test,  y_test  = make_windows(test_scaled,  lookback, days_per_cell, target_idx)

    n_features = X_train.shape[2]
    log.info(f"Train samples: {len(X_train)}  Test samples: {len(X_test)}  "
             f"Features: {n_features}  Lookback: {lookback}")

    return (
        TimeSeriesDataset(X_train, y_train),
        TimeSeriesDataset(X_test,  y_test),
        scaler_target,
        n_features,
    )


# ──────────────────────────────────────────────────────────────────────────────
#  QUANTUM CIRCUITS (PennyLane)
# ──────────────────────────────────────────────────────────────────────────────

class QuantumCircuits:
    """
    Holds all parameterised quantum circuits used in the architecture.

    Parameters
    ----------
    n_total   : total qubits (n = f + l)
    n_latent  : latent qubits (l)
    n_features: classical features per time step
    vqc_layers: number of VQC ansatz layers
    device    : PennyLane device string
    """

    def __init__(
        self,
        n_total: int,
        n_latent: int,
        n_features: int,
        vqc_layers: int,
        device: str = "default.qubit",
    ):
        self.n     = n_total
        self.l     = n_latent
        self.f     = n_total - n_latent     # free qubits after encoding
        self.n_features  = n_features
        self.vqc_layers  = vqc_layers

        self.dev = qml.device(device, wires=n_total)

        # Parameter counts
        self.n_qae_params = self._qae_param_count()
        self.n_vqc_params = self._vqc_param_count()

        log.info(
            f"Circuit layout  n={self.n}  l={self.l}  f={self.f}  "
            f"QAE params={self.n_qae_params}  VQC params={self.n_vqc_params}"
        )

        # Build QNodes
        self.qae_circuit = qml.QNode(self._qae_fn,    self.dev, interface="torch", diff_method="parameter-shift")
        self.vqc_circuit = qml.QNode(self._full_cell, self.dev, interface="torch", diff_method="parameter-shift")

    # ── Parameter count helpers ───────────────────────────────────────────────

    def _qae_param_count(self) -> int:
        """
        Encoder ansatz: 3 rotations per qubit × n qubits + n ZZ-coupling params.
        Mirrors the U_theta + H_ZZ structure from the reference code.
        """
        return 3 * self.n + self.n   # RX-RZ-RX per qubit  +  ZZ entangler

    def _vqc_param_count(self) -> int:
        """
        Each VQC layer: one RY per qubit + entangling CNOT layer (no extra params).
        """
        return self.vqc_layers * self.n

    # ── Sub-circuit building blocks ───────────────────────────────────────────

    def _encoder_ansatz(self, params, wires):
        """
        Hardware-efficient encoder:
          layer 1: RX(θ0), RZ(θ1), RX(θ2)  per qubit      (U_theta style)
          layer 2: ZZ-coupling via CNOT-RZ-CNOT ring        (H_ZZ style)
        """
        n = len(wires)
        # Single-qubit rotations
        for i, w in enumerate(wires):
            qml.RX(params[3 * i],     wires=w)
            qml.RZ(params[3 * i + 1], wires=w)
            qml.RX(params[3 * i + 2], wires=w)
        # ZZ-coupling ring  (n params starting at index 3*n)
        zz_offset = 3 * n
        for i in range(n - 1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])
            qml.RZ(params[zz_offset + i], wires=wires[i + 1])
            qml.CNOT(wires=[wires[i], wires[i + 1]])
        # Ring closure
        qml.CNOT(wires=[wires[-1], wires[0]])
        qml.RZ(params[zz_offset + n - 1], wires=wires[0])
        qml.CNOT(wires=[wires[-1], wires[0]])

    def _angle_embedding(self, features, wires):
        """
        Angle embedding: RX + RY per qubit, cycling through features.
        Up to 2*len(wires) features encoded.
        """
        n_wires = len(wires)
        for i, w in enumerate(wires):
            qml.RX(features[i % len(features)], wires=w)
            qml.RY(features[(i + n_wires) % len(features)], wires=w)

    def _vqc_ansatz(self, params, wires):
        """
        VQC: alternating RY rotations + linear CNOT entangling layers.
        """
        n = len(wires)
        for layer in range(self.vqc_layers):
            offset = layer * n
            for i, w in enumerate(wires):
                qml.RY(params[offset + i], wires=w)
            for i in range(n - 1):
                qml.CNOT(wires=[wires[i], wires[i + 1]])

    # ── QAE circuit (for pretraining) ─────────────────────────────────────────

    def _qae_fn(self, qae_params, input_state_params):
        """
        QAE circuit:
          1. Prepare input state via angle embedding on all n qubits.
          2. Apply encoder ansatz.
          3. Measure expected value of Z on the f "trash" qubits.
             Maximising ⟨0|trash⟩  ≡  minimising 1 - fidelity.
        """
        all_wires    = list(range(self.n))
        latent_wires = list(range(self.l))        # qubits 0..l-1  kept
        trash_wires  = list(range(self.l, self.n)) # qubits l..n-1  trashed

        # Prepare input state
        self._angle_embedding(input_state_params, all_wires)
        # Encoder
        self._encoder_ansatz(qae_params, all_wires)
        # Measure trash qubits — we want them in |0⟩ → maximise ⟨Z⟩
        return [qml.expval(qml.PauliZ(w)) for w in trash_wires]

    # ── Full processor cell (encoder + embedding + VQC) ───────────────────────

    def _full_cell(self, qae_params, vqc_params, prev_latent_params, new_data_params):
        """
        One processor cell:
          1. Re-prepare the latent state from the previous cell output.
          2. Apply encoder → latent qubits retain compressed history;
             freed qubits reset (implicitly by state prep).
          3. Angle-embed new time-step data into freed qubits.
          4. VQC over all n qubits.
          5. Return expectation values of Z on all qubits.
        """
        all_wires    = list(range(self.n))
        latent_wires = list(range(self.l))
        free_wires   = list(range(self.l, self.n))

        # Encode previous state into latent space
        self._angle_embedding(prev_latent_params, all_wires)
        self._encoder_ansatz(qae_params, all_wires)

        # Embed new data into freed qubits
        self._angle_embedding(new_data_params, free_wires)

        # VQC
        self._vqc_ansatz(vqc_params, all_wires)

        return [qml.expval(qml.PauliZ(w)) for w in all_wires]


# ──────────────────────────────────────────────────────────────────────────────
#  QUANTUM AUTOENCODER — PRE-TRAINING
# ──────────────────────────────────────────────────────────────────────────────

class QAEPretrainer(nn.Module):
    """
    Pre-trains the encoder so that trash qubits are disentangled (≈ |0⟩).

    Loss = mean over batch of (1 - mean ⟨Z⟩ on trash qubits)
           ≈ infidelity (since ⟨Z⟩=+1 means qubit is in |0⟩).
    """

    def __init__(self, circuits: QuantumCircuits):
        super().__init__()
        self.circuits = circuits
        self.qae_params = nn.Parameter(
            torch.randn(circuits.n_qae_params) * 0.1
        )

    def forward(self, x_batch: torch.Tensor) -> torch.Tensor:
        """
        x_batch : (B, n_features)  — one time step per sample (for pretraining)
        Returns scalar loss.
        """
        losses = []
        for x in x_batch:
            # Pad / truncate features to match n_total qubits * 2
            # (angle embedding uses 2 rotations per qubit)
            inp = self._prepare_input(x)
            z_vals = self.circuits.qae_circuit(self.qae_params, inp)
            # z_vals[i] ∈ [-1, 1]; +1 means |0⟩. Infidelity = 1 - (z+1)/2 = (1-z)/2
            fidelity = torch.stack([(1.0 + z) / 2.0 for z in z_vals]).mean()
            losses.append(1.0 - fidelity)
        return torch.stack(losses).mean()

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Cycle features to fill n qubits (2 rotations per qubit)."""
        needed = self.circuits.n * 2
        if len(x) >= needed:
            return x[:needed]
        reps = math.ceil(needed / len(x))
        return x.repeat(reps)[:needed]


def pretrain_qae(
    qae: QAEPretrainer,
    dataset: TimeSeriesDataset,
    cfg: dict,
    ckpt_dir: Path,
    tag: str = "qae",
) -> QAEPretrainer:
    """
    Pre-train the QAE encoder and save checkpoints every N epochs.
    Returns the trained QAEPretrainer.
    """
    loader  = DataLoader(dataset, batch_size=cfg["qae_batch_size"], shuffle=True)
    opt     = optim.RMSprop(qae.parameters(), lr=cfg["qae_lr"])
    interval = cfg["qae_weight_save_interval"]

    log.info(f"── QAE pretraining  epochs={cfg['qae_epochs']}  lr={cfg['qae_lr']} ──")
    t0 = time.time()

    for epoch in range(1, cfg["qae_epochs"] + 1):
        qae.train()
        total_loss = 0.0
        for x_batch, _ in loader:
            # Flatten time dimension: use all time steps as independent samples
            B, T, F = x_batch.shape
            x_flat = x_batch.view(B * T, F)
            opt.zero_grad()
            loss = qae(x_flat)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if epoch % interval == 0 or epoch == cfg["qae_epochs"]:
            log.info(f"  QAE epoch {epoch:4d}/{cfg['qae_epochs']}  "
                     f"loss={avg_loss:.6f}  "
                     f"elapsed={time.time()-t0:.1f}s")
            save_checkpoint(
                {
                    "epoch":      epoch,
                    "qae_params": qae.qae_params.detach().clone(),
                    "optim":      opt.state_dict(),
                    "loss":       avg_loss,
                },
                ckpt_dir / f"{tag}_epoch{epoch:04d}.pt",
            )

    log.info(f"QAE pretraining done in {time.time()-t0:.1f}s")
    return qae


# ──────────────────────────────────────────────────────────────────────────────
#  FULL FORECASTING MODEL
# ──────────────────────────────────────────────────────────────────────────────

class QAEForecaster(nn.Module):
    """
    Full architecture:  p sequential processor cells  →  scalar prediction.

    Each cell:
      encoder (frozen QAE params)  +  angle-embed  +  VQC

    The VQC output (expectation values) from the last cell is passed through
    a small classical linear layer to produce the scalar forecast.
    """

    def __init__(
        self,
        circuits: QuantumCircuits,
        frozen_qae_params: torch.Tensor,
        lookback: int,
    ):
        super().__init__()
        self.circuits   = circuits
        self.lookback   = lookback
        self.n          = circuits.n
        self.l          = circuits.l
        self.f          = circuits.f

        # Frozen QAE encoder weights
        self.register_buffer("qae_params", frozen_qae_params)

        # Trainable VQC parameters (shared across all cells)
        self.vqc_params = nn.Parameter(
            torch.randn(circuits.n_vqc_params) * 0.1
        )

        # Classical readout: n expectation values → 1 prediction
        self.readout = nn.Linear(self.n, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, lookback, n_features)
        Returns : (B,) predictions
        """
        B = x.shape[0]
        preds = []

        for b in range(B):
            # Initial latent representation (uniform / |+⟩-like)
            prev_latent = torch.zeros(self.n * 2)   # angle params for all qubits

            for t in range(self.lookback):
                step_features = x[b, t, :]            # (n_features,)
                new_data = self._prepare_free_input(step_features)

                z_vals = self.circuits.vqc_circuit(
                    self.qae_params,
                    self.vqc_params,
                    prev_latent,
                    new_data,
                )
                z_tensor = torch.stack(z_vals)         # (n,)

                # Update prev_latent from latent qubits' readout angles
                # (simple projection: use z_val as rotation angle proxy)
                prev_latent = z_tensor.repeat(2)[:self.n * 2]

            preds.append(z_tensor)

        out = torch.stack(preds)          # (B, n)
        return self.readout(out.float().float()).squeeze(-1)  # (B,)

    def _prepare_free_input(self, x: torch.Tensor) -> torch.Tensor:
        """Prepare features for free qubits (f qubits, 2 rotations each)."""
        needed = self.f * 2
        if len(x) >= needed:
            return x[:needed]
        reps = math.ceil(needed / len(x))
        return x.repeat(reps)[:needed]


def train_forecaster(
    model: QAEForecaster,
    train_dataset: TimeSeriesDataset,
    cfg: dict,
    ckpt_dir: Path,
    tag: str = "vqc",
) -> QAEForecaster:
    """
    Train the full forecasting model (VQC + readout layer).
    Checkpoints saved every N epochs.
    """
    loader   = DataLoader(train_dataset, batch_size=cfg["vqc_batch_size"], shuffle=True)
    opt      = optim.RMSprop(model.parameters(), lr=cfg["vqc_lr"])
    loss_fn  = nn.MSELoss()
    interval = cfg["vqc_weight_save_interval"]

    log.info(f"── VQC forecaster training  epochs={cfg['vqc_epochs']}  lr={cfg['vqc_lr']} ──")
    t0 = time.time()

    for epoch in range(1, cfg["vqc_epochs"] + 1):
        model.train()
        total_loss = 0.0

        for x_batch, y_batch in loader:
            opt.zero_grad()
            preds = model(x_batch)
            loss  = loss_fn(preds, y_batch)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if epoch % interval == 0 or epoch == cfg["vqc_epochs"]:
            log.info(f"  VQC epoch {epoch:4d}/{cfg['vqc_epochs']}  "
                     f"loss={avg_loss:.6f}  "
                     f"elapsed={time.time()-t0:.1f}s")
            save_checkpoint(
                {
                    "epoch":      epoch,
                    "vqc_params": model.vqc_params.detach().clone(),
                    "readout":    model.readout.state_dict(),
                    "optim":      opt.state_dict(),
                    "loss":       avg_loss,
                },
                ckpt_dir / f"{tag}_epoch{epoch:04d}.pt",
            )

    log.info(f"VQC training done in {time.time()-t0:.1f}s")
    return model


# ──────────────────────────────────────────────────────────────────────────────
#  PREDICTION DUMP
# ──────────────────────────────────────────────────────────────────────────────

def dump_predictions(
    model: QAEForecaster,
    dataset: TimeSeriesDataset,
    scaler_target,
    predictions_dir: Path,
    tag: str = "test",
):
    """
    Run inference on *dataset*, inverse-scale the outputs, and write
    one plain-text file per split to *predictions_dir*:

        predictions_dir/
            {tag}_predictions.txt   — one predicted value per line
    """
    predictions_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    loader = DataLoader(dataset, batch_size=16, shuffle=False)
    all_preds = []

    with torch.no_grad():
        for x_batch, _ in loader:
            preds = model(x_batch).cpu().numpy()
            all_preds.append(preds)

    all_preds  = np.concatenate(all_preds)
    preds_orig = scaler_target.inverse_transform(
        all_preds.reshape(-1, 1)
    ).ravel()

    out_path = predictions_dir / f"{tag}_predictions.txt"
    np.savetxt(out_path, preds_orig, fmt="%.6f")
    log.info(f"  {tag.upper()} predictions ({len(preds_orig)} rows) → {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
#  QUANTUM DEPENDENCY RATIO (informational)
# ──────────────────────────────────────────────────────────────────────────────

def compute_qdr(n_latent: int, n_free: int, override=None) -> float:
    """
    QDR = r = n_latent / n_free  (paper Eq. after Eq. 3).
    r > 1 → long-term dominates; r < 1 → short-term dominates.
    """
    if override is not None:
        return float(override)
    return n_latent / n_free if n_free > 0 else float("inf")


# ──────────────────────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    set_seed(CONFIG["seed"])
    t_start = time.time()

    # ── Derived constants ───────────────────────────────────────────────────
    n_total  = CONFIG["n_total_qubits"]
    n_latent = CONFIG["n_latent_qubits"]
    n_free   = n_total - n_latent
    assert n_free > 0, "n_latent must be < n_total"

    qdr = compute_qdr(n_latent, n_free, CONFIG.get("qdr_override"))
    log.info(
        f"Qubit split: n={n_total}  l={n_latent}  f={n_free}  "
        f"QDR={qdr:.3f} ({'long-term dominant' if qdr > 1 else 'short-term dominant'})"
    )

    # ── Directories ─────────────────────────────────────────────────────────
    ckpt_dir      = make_dir(CONFIG["checkpoint_dir"])
    pred_dir      = make_dir(CONFIG["predictions_dir"])
    qae_ckpt      = ckpt_dir / "qae"
    vqc_ckpt      = ckpt_dir / "vqc"
    qae_ckpt.mkdir(exist_ok=True)
    vqc_ckpt.mkdir(exist_ok=True)

    # ── Data ────────────────────────────────────────────────────────────────
    train_ds, test_ds, scaler_target, n_features = load_data(
        train_csv     = CONFIG["train_csv"],
        test_csv      = CONFIG["test_csv"],
        target_col    = CONFIG["target_col"],
        feature_cols  = CONFIG["feature_cols"],
        lookback      = CONFIG["lookback"],
        days_per_cell = CONFIG["days_per_cell"],
    )

    # ── Quantum circuits ─────────────────────────────────────────────────────
    circuits = QuantumCircuits(
        n_total    = n_total,
        n_latent   = n_latent,
        n_features = n_features,
        vqc_layers = CONFIG["vqc_layers"],
        device     = CONFIG["device"],
    )

    # ── Phase 1: Pre-train QAE ───────────────────────────────────────────────
    # Load latest QAE checkpoint
    # latest_qae_ckpt = sorted(qae_ckpt.glob("qae_epoch*.pt"))[-1]
    # ckpt = load_checkpoint(latest_qae_ckpt)
    # log.info(f"Loading QAE checkpoint from {latest_qae_ckpt}")
    # frozen_params = ckpt["qae_params"]
    qae = QAEPretrainer(circuits)
    qae = pretrain_qae(qae, train_ds, CONFIG, qae_ckpt, tag="qae")
    frozen_params = qae.qae_params.detach().clone()

    # ── Phase 2: Train full model ────────────────────────────────────────────
    forecaster = QAEForecaster(
        circuits          = circuits,
        frozen_qae_params = frozen_params,
        lookback          = CONFIG["lookback"],
    )
    forecaster = train_forecaster(forecaster, train_ds, CONFIG, vqc_ckpt, tag="vqc")

    # ── Dump predictions ────────────────────────────────────────────────────
    log.info("── Dumping predictions ──")
    dump_predictions(forecaster, train_ds, scaler_target, pred_dir, tag="train")
    dump_predictions(forecaster, test_ds,  scaler_target, pred_dir, tag="test")

    log.info(
        f"\n{'='*55}\n"
        f"  Predictions written to: {pred_dir.resolve()}\n"
        f"  Total time : {time.time()-t_start:.1f}s\n"
        f"{'='*55}"
    )


if __name__ == "__main__":
    CONFIG["checkpoint_dir"] = f'checkpoints_{CONFIG["target_col"]}'  # relative to cwd
    CONFIG["predictions_dir"] = f'predictions_{CONFIG["target_col"]}'  # raw prediction .txt files go here
    main()