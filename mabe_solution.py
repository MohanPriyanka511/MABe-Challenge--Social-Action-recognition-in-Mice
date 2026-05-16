"""
MABe Challenge - Social Action Recognition in Mice
Dataset : CalMS21 Task 1 (https://data.caltech.edu/records/s0vdx-0k302)
File    : calms21_task1_train.json  (place path in TRAIN_JSON below)

JSON Structure:
{
  "annotator-id_0": {
    "task1/train/mouse001_task1_annotator1": {
        "keypoints":    list  -> shape (T, 2, 2, 7)
                        axes  -> (frames, mouse_id, xy_coord, body_part)
        "scores":       list  -> shape (T, 2, 7)
        "annotations":  list  -> shape (T,)   int  0-3
        "metadata":     dict  -> {"annotator_id": 0, "vocab": {...}}
    },
  }
}

Body parts (idx 0-6): nose, left_ear, right_ear, neck, left_hip, right_hip, tail_base
Behavior classes    : {attack:0, investigation:1, mount:2, other:3}

Saved outputs after training:
  mabe_checkpoint.pth   — full model checkpoint (weights + vocab + input_dim)
  feature_scaler.pkl    — fitted StandardScaler  (required for inference)
  best_mabe_model.pt    — best model weights only (convenience copy)
  mabe_results.png      — training curve + class distribution + confusion matrix
  confusion_matrix.png  — standalone confusion matrix

How to load for inference / app deployment:
  See the load_for_inference() function at the bottom of this file.
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS  (all standard; install via: pip install torch scikit-learn scipy
#           matplotlib seaborn)
# ─────────────────────────────────────────────────────────────────────────────
import json
import os
import sys
import pickle
import warnings

import numpy as np
import torch
import torch.nn as nn
import seaborn as sns
import matplotlib
matplotlib.use('Agg')           # non-interactive backend — safe on all OSes
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import uniform_filter1d

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  — adjust these to your hardware / experiment
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_JSON   = r'C:/Users/mohan/OneDrive/Documents/HonoursFinal Year Project/task1_classic_classification/task1_classic_classification/calms21_task1_train.json'

SEQ_LEN      = 128      # frames per training window
STRIDE_TRAIN = 32       # stride for training windows (smaller = more windows)
STRIDE_VAL   = 64       # stride for validation windows
BATCH_SIZE   = 64
EPOCHS       = 30
LR           = 3e-4
HIDDEN       = 256      # BiLSTM hidden units (per direction)
LAYERS       = 3        # BiLSTM layers
DROPOUT      = 0.4
VOCAB        = ['attack', 'investigation', 'mount', 'other']
N_CLASSES    = 4

# Output file paths
CHECKPOINT_PATH = 'mabe_checkpoint.pth'   # full checkpoint  ← use this in app
SCALER_PATH     = 'feature_scaler.pkl'    # StandardScaler   ← use this in app
BEST_MODEL_PATH = 'best_mabe_model.pt'    # weights-only copy
RESULTS_PNG     = 'mabe_results.png'
CM_PNG          = 'confusion_matrix.png'


# ═════════════════════════════════════════════════════════════════════════════
# 1.  DATA LOADING  — exact CalMS21 Task-1 JSON format
# ═════════════════════════════════════════════════════════════════════════════

def load_task1_json(path: str):
    """
    Parse the CalMS21 Task-1 JSON file.

    Returns
    -------
    sequences : list of np.float32 arrays, each (T, 2, 2, 7)
                axes → (frames, mouse_id, xy_coord, body_part)
    labels    : list of np.int64  arrays, each (T,)   values 0-3
    vocab     : list of str  e.g. ['attack','investigation','mount','other']
    """
    print(f"\nLoading {path} ...")
    with open(path, 'r') as f:
        raw = json.load(f)

    sequences, labels = [], []
    vocab = None

    for annotator_key, seqs_dict in raw.items():
        for seq_id, seq_data in seqs_dict.items():
            kps  = np.array(seq_data['keypoints'],   dtype=np.float32)  # (T,2,2,7)
            anns = np.array(seq_data['annotations'], dtype=np.int64)    # (T,)

            # Extract vocab from metadata (done once)
            if vocab is None and 'metadata' in seq_data:
                meta = seq_data['metadata']
                if isinstance(meta, dict) and 'vocab' in meta:
                    v = meta['vocab']
                    vocab = sorted(v.keys(), key=lambda k: v[k])

            # Replace NaNs with 0 (rare dropped keypoints)
            if np.isnan(kps).any():
                kps = np.nan_to_num(kps, nan=0.0)

            sequences.append(kps)
            labels.append(anns)

    if vocab is None:
        vocab = VOCAB   # fallback to global default

    # Print dataset statistics
    total = sum(len(l) for l in labels)
    print(f"  Sequences   : {len(sequences)}")
    print(f"  Total frames: {total:,}")
    print(f"  Vocab       : {vocab}")
    counts = np.bincount(np.concatenate(labels), minlength=N_CLASSES)
    for i, (name, cnt) in enumerate(zip(vocab, counts)):
        print(f"    [{i}] {name:<15}: {cnt:>8,} frames  ({100*cnt/total:.1f}%)")

    return sequences, labels, vocab


# ═════════════════════════════════════════════════════════════════════════════
# 2.  FEATURE ENGINEERING
#     Input  : (T, 2, 2, 7)  — (frames, mouse, coord, bodypart)
#     Output : (T, F)         — F ≈ 83 engineered features
#
#  Body-part index map (official):
#   0=nose  1=left_ear  2=right_ear  3=neck
#   4=left_hip  5=right_hip  6=tail_base
# ═════════════════════════════════════════════════════════════════════════════

def extract_features(kps: np.ndarray) -> np.ndarray:
    """
    Convert raw keypoints (T, 2, 2, 7) → feature matrix (T, F).

    Features cover:
      - Inter-mouse distances (centroid, nose, tail, smoothed variants)
      - Per-mouse speeds and accelerations
      - Heading angles and relative orientation
      - Body posture (bbox area, body length, hip width)
      - All 7×7 pairwise inter-mouse keypoint distances (contact proxy)
    """
    T = kps.shape[0]
    # Rearrange: (T, mouse, xy, bp) → (T, mouse, bp, xy)
    pose = kps.transpose(0, 1, 3, 2).astype(np.float32)   # (T, 2, 7, 2)

    m1 = pose[:, 0, :, :]   # (T, 7, 2) — resident (black) mouse
    m2 = pose[:, 1, :, :]   # (T, 7, 2) — intruder (white) mouse

    # ── Named keypoints ───────────────────────────────────────────────────────
    nose1, nose2 = m1[:, 0, :], m2[:, 0, :]
    lear1, lear2 = m1[:, 1, :], m2[:, 1, :]   # noqa: F841  (kept for symmetry)
    rear1, rear2 = m1[:, 2, :], m2[:, 2, :]   # noqa: F841
    neck1, neck2 = m1[:, 3, :], m2[:, 3, :]   # noqa: F841
    lhip1, lhip2 = m1[:, 4, :], m2[:, 4, :]
    rhip1, rhip2 = m1[:, 5, :], m2[:, 5, :]
    tail1, tail2 = m1[:, 6, :], m2[:, 6, :]

    # Centroids
    c1 = m1.mean(axis=1)   # (T, 2)
    c2 = m2.mean(axis=1)

    # ── Euclidean distance helper ─────────────────────────────────────────────
    def d(a, b):
        return np.linalg.norm(a - b, axis=1, keepdims=True)

    # ── Inter-mouse distances ─────────────────────────────────────────────────
    d_centroid        = d(c1, c2)
    d_nose_nose       = d(nose1, nose2)
    d_nose1_cent2     = d(nose1, c2)       # nose of resident → body of intruder
    d_nose2_cent1     = d(nose2, c1)       # nose of intruder → body of resident
    d_nose1_tail2     = d(nose1, tail2)    # sniffing-tail proxy
    d_nose2_tail1     = d(nose2, tail1)

    # Smoothed distance variants (reduce per-frame jitter)
    d_nose_nose_smooth = uniform_filter1d(d_nose_nose,  size=9, axis=0)
    d_cent_smooth      = uniform_filter1d(d_centroid,   size=9, axis=0)
    d_cent_fast        = uniform_filter1d(d_centroid,   size=3, axis=0)
    d_cent_mid         = uniform_filter1d(d_centroid,   size=15, axis=0)

    # Minimum distance across all close-contact proxies
    min_d_all = np.minimum.reduce([
        d_nose_nose, d_nose1_cent2, d_nose2_cent1,
        d_nose1_tail2, d_nose2_tail1
    ])

    # ── Velocities ───────────────────────────────────────────────────────────
    def speed(pts):
        """Frame-to-frame displacement magnitude."""
        v = np.zeros((T, 1), np.float32)
        v[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1, keepdims=True)
        return v

    sp1      = speed(c1)
    sp2      = speed(c2)
    sp_nose1 = speed(nose1)
    sp_nose2 = speed(nose2)
    rel_sp   = np.abs(sp1 - sp2)   # relative speed (chasing proxy)
    sum_sp   = sp1 + sp2            # total activity

    # ── Accelerations ─────────────────────────────────────────────────────────
    def accel(sp):
        a = np.zeros_like(sp)
        a[1:] = np.abs(np.diff(sp, axis=0))
        return a

    acc1 = accel(sp1)
    acc2 = accel(sp2)

    # ── Heading angles ────────────────────────────────────────────────────────
    def heading_angle(nose, tail):
        dx = nose[:, 0] - tail[:, 0]
        dy = nose[:, 1] - tail[:, 1]
        return np.arctan2(dy, dx).reshape(-1, 1)

    ang1         = heading_angle(nose1, tail1)
    ang2         = heading_angle(nose2, tail2)
    ang_diff     = ang1 - ang2
    ang_diff_abs = np.abs(ang_diff)
    cos_ang_diff = np.cos(ang_diff)
    sin_ang_diff = np.sin(ang_diff)

    # Is each mouse facing the other?
    vec12        = c2 - c1
    ang_approach = np.arctan2(vec12[:, 1:2], vec12[:, 0:1])
    ang_face1    = np.abs(ang1 - ang_approach)             # resident facing intruder
    ang_face2    = np.abs(ang2 - (ang_approach + np.pi))   # intruder facing resident

    # ── Body posture ─────────────────────────────────────────────────────────
    def bbox_area(m):
        return ((m[:, :, 0].max(1) - m[:, :, 0].min(1)) *
                (m[:, :, 1].max(1) - m[:, :, 1].min(1))).reshape(-1, 1)

    area1      = bbox_area(m1)
    area2      = bbox_area(m2)
    area_ratio = area1 / (area2 + 1e-6)   # posture dominance proxy
    body_len1  = d(nose1, tail1)
    body_len2  = d(nose2, tail2)
    hip_w1     = d(lhip1, rhip1)
    hip_w2     = d(lhip2, rhip2)

    # ── All 7×7 pairwise inter-mouse distances (49 features) ─────────────────
    # Captures fine-grained contact / proximity
    pw = np.concatenate([
        d(m1[:, i, :], m2[:, j, :])
        for i in range(7) for j in range(7)
    ], axis=1)   # (T, 49)

    # ── Concatenate all features ──────────────────────────────────────────────
    feats = np.concatenate([
        # distances  (11 features)
        d_centroid, d_cent_smooth, d_cent_fast, d_cent_mid,
        d_nose_nose, d_nose_nose_smooth,
        d_nose1_cent2, d_nose2_cent1,
        d_nose1_tail2, d_nose2_tail1,
        min_d_all,
        # speeds & accelerations  (8 features)
        sp1, sp2, rel_sp, sum_sp,
        sp_nose1, sp_nose2,
        acc1, acc2,
        # angles  (8 features)
        ang1, ang2, ang_diff_abs,
        cos_ang_diff, sin_ang_diff,
        ang_face1, ang_face2,
        ang_approach,
        # body shape  (7 features)
        area1, area2, area_ratio,
        body_len1, body_len2,
        hip_w1, hip_w2,
        # pairwise distances  (49 features)
        pw,
    ], axis=1)   # (T, 83)

    return feats.astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# 3.  STANDARD SCALER
#     Fit on training data only; apply to val / test / inference.
# ═════════════════════════════════════════════════════════════════════════════

def fit_scaler(sequences: list) -> StandardScaler:
    """Fit a StandardScaler on all training frames and return it."""
    print("  Extracting features for scaler fitting...")
    all_feats = np.concatenate([extract_features(s) for s in sequences], axis=0)
    scaler = StandardScaler()
    scaler.fit(all_feats)
    print(f"  Feature dim : {all_feats.shape[1]}")
    print(f"  Scaler fitted on {len(all_feats):,} frames")
    return scaler


def scale_sequence(kps: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Extract features from one sequence and apply the fitted scaler."""
    feats = extract_features(kps)
    return scaler.transform(feats).astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# 4.  DATASET  — sliding-window approach
# ═════════════════════════════════════════════════════════════════════════════

class MaBeDataset(Dataset):
    """
    Sliding-window dataset over keypoint sequences.

    Each item is a (features, labels) pair of length SEQ_LEN.
    The last (possibly short) window is zero-padded; padded frames
    receive label -1 so they are masked out in the loss.
    """

    def __init__(self, sequences, labels, scaler, seq_len=128, stride=32):
        self.windows = []
        for kps, lab in zip(sequences, labels):
            feats = scale_sequence(kps, scaler)   # (T, F)
            T = feats.shape[0]
            starts = range(0, max(1, T - seq_len + 1), stride)
            for s in starts:
                e     = min(s + seq_len, T)
                f_win = feats[s:e]
                l_win = lab[s:e]
                if len(f_win) < seq_len:
                    pad   = seq_len - len(f_win)
                    f_win = np.pad(f_win, ((0, pad), (0, 0)))
                    l_win = np.pad(l_win, (0, pad), constant_values=-1)
                self.windows.append((
                    f_win.astype(np.float32),
                    l_win.astype(np.int64)
                ))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        x, y = self.windows[idx]
        return torch.from_numpy(x), torch.from_numpy(y)


def make_weighted_sampler(dataset: MaBeDataset) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler so every class appears equally often
    during training — the primary fix for the heavy class-imbalance
    (>80 % of frames are 'other').
    """
    all_labels = []
    for _, y in dataset.windows:
        valid = y[y >= 0]
        all_labels.extend(valid.tolist())

    counts  = np.bincount(all_labels, minlength=N_CLASSES).astype(float)
    class_w = 1.0 / (counts + 1e-6)

    window_weights = []
    for _, y in dataset.windows:
        valid = y[y >= 0]
        if len(valid) == 0:
            window_weights.append(1.0)
        else:
            window_weights.append(float(class_w[valid].mean()))

    return WeightedRandomSampler(
        weights=window_weights,
        num_samples=len(window_weights),
        replacement=True
    )


# ═════════════════════════════════════════════════════════════════════════════
# 5.  MODEL  — BiLSTM + multi-scale temporal conv head
# ═════════════════════════════════════════════════════════════════════════════

class MABeModel(nn.Module):
    """
    Frame-level behaviour classifier.

    Architecture:
      Input projection (MLP + LayerNorm)
        → Bidirectional LSTM  (3 layers)
        → Multi-scale 1-D convolutions (kernel 3, 7, 15)
        → Frame-wise linear head  → N_CLASSES logits
    """

    def __init__(self, input_dim: int, hidden: int = 256,
                 layers: int = 3, n_classes: int = 4, drop: float = 0.4):
        super().__init__()

        # Input projection — maps raw features into a fixed 256-dim space
        self.proj = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )

        # Bidirectional LSTM — captures long-range temporal context
        self.lstm = nn.LSTM(
            256, hidden,
            num_layers=layers,
            batch_first=True,
            dropout=drop,
            bidirectional=True
        )
        self.lstm_norm = nn.LayerNorm(hidden * 2)

        # Multi-scale temporal convolutions — captures short / medium bursts
        D = hidden * 2
        self.conv3  = nn.Conv1d(D, 128, kernel_size=3,  padding=1)
        self.conv7  = nn.Conv1d(D, 128, kernel_size=7,  padding=3)
        self.conv15 = nn.Conv1d(D, 128, kernel_size=15, padding=7)
        self.conv_norm = nn.BatchNorm1d(384)

        # Final per-frame classifier
        self.head = nn.Sequential(
            nn.Linear(D + 384, 256),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(256, n_classes)
        )

    def forward(self, x):                           # x: (B, T, F)
        x   = self.proj(x)                          # (B, T, 256)
        out, _ = self.lstm(x)                       # (B, T, 2H)
        out = self.lstm_norm(out)

        ct  = out.transpose(1, 2)                   # (B, 2H, T) for Conv1d
        c3  = torch.relu(self.conv3(ct))
        c7  = torch.relu(self.conv7(ct))
        c15 = torch.relu(self.conv15(ct))
        cc  = torch.cat([c3, c7, c15], dim=1)       # (B, 384, T)
        cc  = self.conv_norm(cc).transpose(1, 2)    # (B, T, 384)

        combined = torch.cat([out, cc], dim=-1)     # (B, T, 2H+384)
        return self.head(combined)                  # (B, T, C)


# ═════════════════════════════════════════════════════════════════════════════
# 6.  TRAINING UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, optimizer, criterion, scheduler):
    """One full pass over the training DataLoader."""
    model.train()
    total_loss, n = 0.0, 0

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        mask = (y >= 0)           # ignore padded frames (label == -1)
        if not mask.any():
            continue

        optimizer.zero_grad()
        logits = model(x)         # (B, T, C)
        loss   = criterion(logits[mask], y[mask])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n += 1

    scheduler.step()
    return total_loss / max(n, 1)


@torch.no_grad()
def eval_epoch(model, loader, vocab):
    """
    Evaluate model on a DataLoader.

    Returns
    -------
    f1     : float  — weighted F1 score
    y_true : np.ndarray of true labels
    y_pred : np.ndarray of predicted labels
    """
    model.eval()
    all_pred, all_true = [], []

    for x, y in loader:
        logits = model(x.to(DEVICE))
        preds  = logits.argmax(-1).cpu().numpy()   # (B, T)
        for p, yt in zip(preds, y.numpy()):
            mask = yt >= 0
            all_pred.extend(p[mask].tolist())
            all_true.extend(yt[mask].tolist())

    f1 = f1_score(all_true, all_pred, average='weighted', zero_division=0)
    return f1, np.array(all_true), np.array(all_pred)


# ═════════════════════════════════════════════════════════════════════════════
# 7.  SAVE / LOAD UTILITIES
#     These are the functions your app will use at inference time.
# ═════════════════════════════════════════════════════════════════════════════

def save_scaler(scaler: StandardScaler, path: str = SCALER_PATH) -> None:
    """
    Persist the fitted StandardScaler to disk with pickle.
    Required at inference time to transform raw features identically
    to how training data was transformed.
    """
    with open(path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  Scaler saved → {path}")

    # Quick verification
    with open(path, 'rb') as f:
        loaded = pickle.load(f)
    assert loaded is not None, "Scaler verification failed!"
    print("  Scaler verification: OK")


def save_checkpoint(model: nn.Module, scaler: StandardScaler,
                    vocab: list, input_dim: int,
                    checkpoint_path: str = CHECKPOINT_PATH,
                    scaler_path: str = SCALER_PATH) -> None:
    """
    Save a full checkpoint that contains everything needed for inference:
      - model weights
      - model hyper-parameters (so the architecture can be reconstructed)
      - vocabulary (class index → name mapping)
      - input feature dimension

    Also saves the scaler separately because some apps load only one file.
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'vocab'           : vocab,
        'input_dim'       : input_dim,
        # Architecture hyper-parameters — needed to rebuild MABeModel exactly
        'hidden'          : HIDDEN,
        'layers'          : LAYERS,
        'n_classes'       : N_CLASSES,
        'dropout'         : DROPOUT,
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"  Checkpoint saved → {checkpoint_path}")

    save_scaler(scaler, scaler_path)


def load_for_inference(checkpoint_path: str = CHECKPOINT_PATH,
                       scaler_path: str = SCALER_PATH):
    """
    Load the trained model and scaler for use in an app / inference pipeline.

    Returns
    -------
    model  : MABeModel in eval mode on DEVICE
    scaler : fitted StandardScaler
    vocab  : list of str  e.g. ['attack','investigation','mount','other']

    Example usage
    -------------
    model, scaler, vocab = load_for_inference()

    # kps_new : np.ndarray of shape (T, 2, 2, 7)
    feats  = scale_sequence(kps_new, scaler)          # (T, F)
    x      = torch.from_numpy(feats).unsqueeze(0).to(DEVICE)  # (1, T, F)
    with torch.no_grad():
        logits = model(x)                             # (1, T, 4)
        preds  = logits.argmax(-1).squeeze().cpu().numpy()  # (T,)
    predicted_behaviors = [vocab[p] for p in preds]
    """
    print(f"\nLoading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)

    model = MABeModel(
        input_dim = ckpt['input_dim'],
        hidden    = ckpt.get('hidden',    HIDDEN),
        layers    = ckpt.get('layers',    LAYERS),
        n_classes = ckpt.get('n_classes', N_CLASSES),
        drop      = ckpt.get('dropout',   DROPOUT),
    ).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)

    vocab = ckpt['vocab']
    print(f"  Model loaded  | input_dim={ckpt['input_dim']}  vocab={vocab}")
    return model, scaler, vocab


# ═════════════════════════════════════════════════════════════════════════════
# 8.  PLOTTING
# ═════════════════════════════════════════════════════════════════════════════

def plot_all(train_losses, val_f1s, y_true, y_pred, vocab):
    """
    Save two figures:
      mabe_results.png    — 3-panel summary (loss curve, class dist, CM)
      confusion_matrix.png — full-size confusion matrix via seaborn
    """
    # ── 3-panel summary ───────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('MABe — Social Action Recognition in Mice',
                 fontsize=14, fontweight='bold')

    # Panel 1: training curve
    ep  = range(1, len(train_losses) + 1)
    ax  = axes[0]
    ax2 = ax.twinx()
    ax.plot(ep, train_losses, 'b-o', ms=3, label='Train Loss')
    ax2.plot(ep, val_f1s, 'r-s', ms=3, label='Val F1')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss', color='b')
    ax2.set_ylabel('Weighted F1', color='r')
    ax.set_title('Training Curve')
    ax.legend(loc='upper left')
    ax2.legend(loc='upper right')

    # Panel 2: class distribution (true vs predicted)
    ax      = axes[1]
    x_pos   = np.arange(N_CLASSES)
    true_c  = np.bincount(y_true, minlength=N_CLASSES)
    pred_c  = np.bincount(y_pred, minlength=N_CLASSES)
    w       = 0.35
    ax.bar(x_pos - w / 2, true_c, w, label='True',      color='#378ADD', alpha=0.8)
    ax.bar(x_pos + w / 2, pred_c, w, label='Predicted', color='#D85A30', alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(vocab, rotation=15)
    ax.set_title('Class Distribution')
    ax.set_ylabel('Frames')
    ax.legend()

    # Panel 3: normalised confusion matrix
    ax = axes[2]
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(N_CLASSES))
    ax.set_xticklabels(vocab, rotation=30, ha='right')
    ax.set_yticks(range(N_CLASSES))
    ax.set_yticklabels(vocab)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix (normalised)')
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, f'{cm[i, j]:.2f}',
                    ha='center', va='center',
                    color='white' if cm[i, j] > 0.5 else 'black',
                    fontsize=9)
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig(RESULTS_PNG, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved → {RESULTS_PNG}")

    # ── Standalone seaborn confusion matrix ───────────────────────────────────
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=vocab,
        yticklabels=vocab
    )
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(CM_PNG, dpi=160, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved → {CM_PNG}")


# ═════════════════════════════════════════════════════════════════════════════
# 9.  DEMO PREDICTIONS  — printed sample to eyeball model quality
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def demo_predictions(model, val_ds, vocab, n: int = 5):
    """
    Print frame-by-frame predictions for the first `n` validation windows
    so you can quickly sanity-check the model without running full eval.
    """
    model.eval()
    print("\n" + "=" * 60)
    print("DEMO — Sample Predictions (first 20 frames shown per window)")
    print("=" * 60)

    for i in range(min(n, len(val_ds))):
        x, y   = val_ds[i]
        logits = model(x.unsqueeze(0).to(DEVICE))
        probs  = torch.softmax(logits, dim=-1).cpu().numpy()[0]   # (T, C)
        preds  = logits.argmax(-1).cpu().numpy()[0]               # (T,)
        true   = y.numpy()                                        # (T,)

        valid  = true >= 0
        t_show = true[valid][:20]
        p_show = preds[valid][:20]
        conf   = probs[valid][:20].max(axis=1)

        print(f"\n  Window {i}")
        print(f"  {'Frame':<6} {'True':<15} {'Pred':<15} {'Conf':>6}  OK?")
        print(f"  {'-' * 50}")
        for fi, (t, p, c) in enumerate(zip(t_show, p_show, conf)):
            ok = '✓' if t == p else '✗'
            print(f"  {fi:<6} {vocab[t]:<15} {vocab[p]:<15} {c * 100:>5.1f}%  {ok}")

    # Per-class accuracy from the already-computed global results
    print()


# ═════════════════════════════════════════════════════════════════════════════
# 10. MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  MABe Challenge — Social Action Recognition in Mice")
    print(f"  Device : {DEVICE}")
    print("=" * 60)

    # ── Sanity check: data file exists ────────────────────────────────────────
    if not os.path.exists(TRAIN_JSON):
        print(f"\nERROR: '{TRAIN_JSON}' not found.")
        print("Download from: https://data.caltech.edu/records/s0vdx-0k302")
        print("Extract 'task1_classic_classification.zip' and update TRAIN_JSON.")
        sys.exit(1)

    # ── Load data ─────────────────────────────────────────────────────────────
    sequences, labels, vocab = load_task1_json(TRAIN_JSON)

    # ── Train / val split  (80 / 20 by sequence) ─────────────────────────────
    np.random.seed(42)
    idx   = np.random.permutation(len(sequences))
    split = int(0.8 * len(sequences))
    tr_idx, va_idx = idx[:split], idx[split:]

    tr_seqs = [sequences[i] for i in tr_idx]
    tr_labs = [labels[i]    for i in tr_idx]
    va_seqs = [sequences[i] for i in va_idx]
    va_labs = [labels[i]    for i in va_idx]

    print(f"\nTrain sequences: {len(tr_seqs)}  |  Val sequences: {len(va_seqs)}")

    # ── Fit scaler on train data only ─────────────────────────────────────────
    print("\nFitting feature scaler on training data...")
    scaler = fit_scaler(tr_seqs)

    # ── Build datasets ────────────────────────────────────────────────────────
    print("\nBuilding sliding-window datasets...")
    tr_ds = MaBeDataset(tr_seqs, tr_labs, scaler, SEQ_LEN, STRIDE_TRAIN)
    va_ds = MaBeDataset(va_seqs, va_labs, scaler, SEQ_LEN, STRIDE_VAL)
    print(f"  Train windows : {len(tr_ds)}")
    print(f"  Val windows   : {len(va_ds)}")

    # ── Weighted sampler to handle severe class imbalance ─────────────────────
    sampler   = make_weighted_sampler(tr_ds)
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE,
                           sampler=sampler, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE,
                           shuffle=False,  num_workers=0)

    # ── Build model ───────────────────────────────────────────────────────────
    sample_x, _ = tr_ds[0]
    input_dim   = sample_x.shape[-1]
    model = MABeModel(input_dim, HIDDEN, LAYERS, N_CLASSES, DROPOUT).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel  |  input_dim={input_dim}  trainable_params={n_params:,}")

    # ── Class-weighted loss to further combat imbalance ───────────────────────
    all_flat = np.concatenate(tr_labs)
    counts   = np.bincount(all_flat, minlength=N_CLASSES).astype(float)
    cw       = 1.0 / (counts + 1e-6)
    cw       = cw / cw.sum() * N_CLASSES    # normalise so weights sum to N_CLASSES
    print(f"Class weights : { {v: round(w, 2) for v, w in zip(vocab, cw)} }")

    criterion = nn.CrossEntropyLoss(
        weight        = torch.tensor(cw, dtype=torch.float32).to(DEVICE),
        ignore_index  = -1,     # ignore padded frames
        label_smoothing = 0.05  # prevents over-confident predictions
    )
    optimizer  = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # ── Training loop ─────────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print(f"{'Epoch':<8} {'Loss':<12} {'Val F1':<12} {'Status'}")
    print("-" * 60)

    train_losses, val_f1s = [], []
    best_f1, best_epoch   = 0.0, 0

    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, tr_loader, optimizer, criterion, scheduler)
        f1, y_true, y_pred = eval_epoch(model, va_loader, vocab)

        train_losses.append(loss)
        val_f1s.append(f1)

        tag = ""
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            tag = "  ← best"

        print(f"{epoch:<8} {loss:<12.4f} {f1:<12.4f}{tag}")

    # ── Load best weights ─────────────────────────────────────────────────────
    print(f"\nBest Val F1: {best_f1:.4f}  (epoch {best_epoch})")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))

    # ── Final evaluation ──────────────────────────────────────────────────────
    print("\nRunning final evaluation on best checkpoint...")
    f1_final, y_true, y_pred = eval_epoch(model, va_loader, vocab)
    print(f"Final Val F1 : {f1_final:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=vocab, zero_division=0))

    # ── Demo predictions ──────────────────────────────────────────────────────
    demo_predictions(model, va_ds, vocab, n=5)

    # ── Save full checkpoint + scaler (needed for app / inference) ────────────
    print("\nSaving model checkpoint and scaler...")
    save_checkpoint(model, scaler, vocab, input_dim,
                    CHECKPOINT_PATH, SCALER_PATH)

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nGenerating plots...")
    plot_all(train_losses, val_f1s, y_true, y_pred, vocab)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"  {BEST_MODEL_PATH:<30} — best model weights only")
    print(f"  {CHECKPOINT_PATH:<30} — full checkpoint (use this in your app)")
    print(f"  {SCALER_PATH:<30} — feature scaler    (use this in your app)")
    print(f"  {RESULTS_PNG:<30} — training summary plot")
    print(f"  {CM_PNG:<30} — confusion matrix plot")
    print("=" * 60)

    # ── Quick inference demo to confirm saved files work ─────────────────────
    print("\nVerifying saved checkpoint can be loaded for inference...")
    m2, s2, v2 = load_for_inference(CHECKPOINT_PATH, SCALER_PATH)
    print(f"  Inference load OK | vocab={v2}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    main()