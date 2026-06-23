"""
patchhar_lite.py  (v4)
======================
PatchHAR-Lite — lightweight patch-based Transformer for wearable HAR.
Derived from PatchHAR v3; redesigned for parameter efficiency and low latency.

Key changes vs v3
─────────────────
L1  HarmonicTimeCond  
L2  PerPatchMaskPred  
L3  DepthConvMixer    
L4  FFN absorbed into 
L5  Flash Attention via scaled_dot_product_attention (zero-cost)
L6  ActivityGate sparse patching (top-75 % of patches by salience)
L7  Knowledge-distillation loss from frozen PatchHARv3 teacher (optional)


───────────────────────────────
C1  Dual-domain patch embedding (time + FFT gate)
C2  CALANet-style hierarchical skip aggregation
C4  Multi-scale patching (25 / 50 / 100 samples)
C5  Frequency-aware data augmentation
C6  Label smoothing + learnable temperature τ
C7  Per-class EMA prototype memory bank
C8  Stochastic depth (layer-drop)
C9  Manifold Mixup on patch embeddings

(C3 CircadianBias and C10 ReconHead are superseded by L1 and L2 respectively.)

Projected parameter count : ~170 K  (vs ~2 M for v3)
Projected latency gain    : ~60 % on GPU vs v3

Run
───
  python patchhar_lite.py
  python patchhar_lite.py --disable L6            # no sparse patching
  python patchhar_lite.py --teacher /path/wts.pth # with KD
  python patchhar_lite.py --folds 3 --fold_id 0
"""

from __future__ import annotations
import math, random, json, warnings, argparse, copy
warnings.filterwarnings("ignore")

from pathlib import Path
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (f1_score, confusion_matrix,
                             classification_report,
                             precision_recall_fscore_support)
import time, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

try:
    import umap as _umap_mod
    _HAS_UMAP = True
except ImportError:
    _HAS_UMAP = False


# =============================================================================
# Contribution flags
# =============================================================================
class ContribConfig:
    # --- new (v4) ---
    L1_HARMONIC_TIME_COND  = True
    L2_PER_PATCH_MASK_PRED = True
    L3_DEPTH_CONV_MIXER    = True
    L4_REMOVE_MOE          = True
    L5_FLASH_ATTENTION     = True
    L6_ACTIVITY_GATE       = True
    L7_KNOWLEDGE_DISTILL   = True

    # --- retained from v3 ---
    C1_DUAL_DOMAIN_EMBEDDING = True
    C2_CALANET_SKIP_AGG      = True
    C4_MULTISCALE_PATCHING   = False
    C5_FREQ_AUGMENTATION     = True
    C6_LABEL_SMOOTH_TEMP     = True
    C7_PROTOTYPE_MEMORY      = True
    C8_STOCHASTIC_DEPTH      = True
    C9_MANIFOLD_MIXUP        = True


CC = ContribConfig()


# =============================================================================
# CLI arguments
# =============================================================================
def _parse_args():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--disable", nargs="*", default=[], metavar="Xn")
    p.add_argument("--folds",   type=int,  default=5)
    p.add_argument("--fold_id", type=int,  default=None)
    p.add_argument("--teacher", type=str,  default=None,
                   help="Path to PatchHARv3 .pth checkpoint for KD")
    args, _ = p.parse_known_args()
    for flag in (args.disable or []):
        attr = flag.upper()
        if hasattr(CC, attr):
            setattr(CC, attr, False)
            print(f"  [Ablation] {attr} DISABLED")
        else:
            print(f"  [Warn] Unknown flag: {flag}")
    return args


_args = _parse_args()
N_FOLDS        = _args.folds
FOLD_ONLY      = _args.fold_id
TEACHER_PATH   = _args.teacher


# =============================================================================
# Configuration
# =============================================================================
class Config:
    # Paths
    PROC_DIR   = Path("/mnt/share/ali/processed/")
    OUTPUT_DIR = Path("/mnt/share/ali/processed/patchhar_lite_results/")

    # Cross-validation
    N_FOLDS               = N_FOLDS
    VAL_FRAC_OF_NONTRAIN  = 1 / 8

    # Signal
    SIGNAL_RATE = 100
    WINDOW_SIZE = 3000
    PATCH_LEN   = 25
    CHANNELS    = 3
    N_PATCHES   = WINDOW_SIZE // PATCH_LEN  # 120

    # [C4] multi-scale
    PATCH_LENS_MULTI = [25, 50, 100]

    # Model — same width/depth as v3 for fair comparison; param savings come
    # from architectural fixes not from shrinking D_MODEL / N_LAYERS.
    D_MODEL  = 64
    N_HEADS  = 2
    N_LAYERS = 3
    DROPOUT  = 0.25

    # [L6] sparse patching
    KEEP_RATIO     = 0.75   # fraction of patches to keep after ActivityGate
    GATE_TRAIN     = True   # apply gate during training too

    # [L7] knowledge distillation
    KD_TEMPERATURE = 4.0
    KD_ALPHA       = 0.5    # weight of soft (KD) loss vs hard (CE) loss

    # [C8]
    SD_DROP_MAX = 0.10

    # [C6]
    LABEL_SMOOTH_EPS = 0.10

    # [C7]
    PROTO_MOMENTUM = 0.95
    PROTO_ALPHA    = 0.30

    # [L2] per-patch recon
    RECON_LAMBDA = 0.10

    # Training
    BATCH_SIZE          = 32
    EPOCHS              = 30
    LR                  = 1e-3
    WEIGHT_DECAY        = 1e-4
    MAX_GRAD_NORM       = 1.0
    EARLY_STOP_PATIENCE = 8
    SEED                = 42
    MIXUP_ALPHA         = 0.2
    TC_LAMBDA           = 0.05

    def _update(self, actual_window: int):
        self.WINDOW_SIZE = actual_window
        self.N_PATCHES   = actual_window // self.PATCH_LEN


cfg = Config()
cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Reproducibility & device
# =============================================================================
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


seed_everything(cfg.SEED)

GPU    = torch.cuda.is_available()
device = torch.device("cuda" if GPU else "cpu")
print(f"Device : {device}")
if GPU:
    print(f"GPU    : {torch.cuda.get_device_name(0)}")


def amp_ctx():
    if GPU:
        try:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        except Exception:
            from torch.cuda.amp import autocast
            return autocast()
    return nullcontext()


# =============================================================================
# Data discovery
# =============================================================================
def discover(proc_dir: Path):
    files = sorted(proc_dir.glob("P*.npz"))
    if not files:
        raise FileNotFoundError(f"No P*.npz files in {proc_dir}")

    label_set, pids = set(), []
    for f in files:
        pid = f.stem
        try:
            n = int(pid[1:])
            if not (1 <= n <= 151):
                continue
        except (ValueError, IndexError):
            continue
        try:
            d = np.load(f, allow_pickle=True)
            label_set.update(str(l) for l in d["y"])
            pids.append(pid)
        except Exception as e:
            print(f"  [WARN] {f.name}: {e}")

    classes      = sorted(label_set)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for i, c in enumerate(classes)}
    print(f"Discovered {len(pids)} participants, "
          f"{len(classes)} classes: {classes}")
    return pids, classes, class_to_idx, idx_to_class


pids_all, CLASSES, class_to_idx, idx_to_class = discover(cfg.PROC_DIR)
NUM_CLASSES = len(CLASSES)


# =============================================================================
# Subject-wise 5-fold CV split  (7:1:2 — identical logic to v3)
# =============================================================================
def make_cv_folds(pids, n_folds=5, seed=42):
    rng = np.random.default_rng(seed)
    shuffled = list(pids)
    rng.shuffle(shuffled)

    chunks = []
    step   = len(shuffled) / n_folds
    for i in range(n_folds):
        lo = int(round(i * step))
        hi = int(round((i + 1) * step))
        chunks.append(shuffled[lo:hi])

    folds = []
    for f in range(n_folds):
        test_pids  = chunks[f]
        remaining  = []
        for i, ch in enumerate(chunks):
            if i != f:
                remaining.extend(ch)
        n_val      = max(1, math.ceil(len(remaining) / 8))
        val_pids   = remaining[:n_val]
        train_pids = remaining[n_val:]
        folds.append({"fold": f, "train": train_pids,
                      "val": val_pids, "test": test_pids})
        print(f"  Fold {f}: train={len(train_pids):3d} | "
              f"val={len(val_pids):3d} | test={len(test_pids):3d}  "
              f"(ratio ≈ {len(train_pids)/len(shuffled):.2f}:"
              f"{len(val_pids)/len(shuffled):.2f}:"
              f"{len(test_pids)/len(shuffled):.2f})")
    return folds


print("\n── Building CV folds ──")
CV_FOLDS = make_cv_folds(pids_all, n_folds=N_FOLDS, seed=cfg.SEED)


# =============================================================================
# Time-of-day features
# =============================================================================
def time_features(ns: int) -> np.ndarray:
    ts  = pd.to_datetime(int(ns), unit="ns", utc=True).tz_convert(None)
    out = np.zeros(5, dtype=np.float32)
    out[0] = ts.hour      / 24.0
    out[1] = ts.minute    / 60.0
    out[2] = ts.weekday() / 7.0
    out[3] = float(ts.weekday() >= 5)
    out[4] = float(ts.hour // 6) / 3.0
    return out


# =============================================================================
# [C5] Frequency-aware data augmentation (unchanged from v3)
# =============================================================================
def _bandpass_jitter(sig):
    T, C = sig.shape; out = sig.copy()
    band = random.choice(["low", "mid", "high"])
    for c in range(C):
        f = np.fft.rfft(out[:, c]); n = len(f)
        if   band == "low":  f[n//3:]   = 0
        elif band == "mid":  f[:n//4]   = 0; f[n//2:] = 0
        else:                f[:2*n//3] = 0
        out[:, c] = np.fft.irfft(f, n=T)
    return out

def _axis_permute(sig):
    idx = list(range(sig.shape[1])); random.shuffle(idx)
    return sig[:, idx]

def _magnitude_scale(sig):
    return sig * np.random.uniform(0.8, 1.2, size=(1, sig.shape[1]))

def _time_warp(sig):
    T, C   = sig.shape
    factor = random.choice([0.9, 0.95, 1.0, 1.05, 1.1])
    new_T  = max(T, int(round(T * factor)))
    warped = np.zeros((new_T, C), dtype=sig.dtype)
    for c in range(C):
        warped[:, c] = np.interp(
            np.linspace(0, T-1, new_T), np.arange(T), sig[:, c])
    if new_T >= T:
        return warped[:T]
    out = np.zeros((T, C), dtype=sig.dtype)
    out[:new_T] = warped
    return out

def freq_augment(sig):
    fn = random.choice([_bandpass_jitter, _axis_permute,
                        _magnitude_scale, _time_warp])
    return fn(sig)


# =============================================================================
# Dataset (unchanged from v3)
# =============================================================================
class WindowDataset(Dataset):
    def __init__(self, pid_list, proc_dir, class_to_idx, is_train=False):
        self.entries    = []
        self.is_train   = is_train
        proc_dir        = Path(proc_dir)
        self.patch_lens = (cfg.PATCH_LENS_MULTI if CC.C4_MULTISCALE_PATCHING
                           else [cfg.PATCH_LEN])
        _set = False

        for pi, pid in enumerate(pid_list):
            path = proc_dir / f"{pid}.npz"
            if not path.exists():
                continue
            try:
                npz = np.load(path, allow_pickle=True)
            except Exception as e:
                print(f"  [WARN] {path.name}: {e}"); continue

            W = npz["X"].astype(np.float32)
            L = npz["y"].astype(str)
            F = npz["t"].astype("datetime64[ns]").astype(np.int64)
            order = np.argsort(F)
            W, L, F = W[order], L[order], F[order]

            if not _set:
                if W.shape[1] != cfg.WINDOW_SIZE:
                    cfg._update(W.shape[1])
                _set = True

            for w, lab, f in zip(W, L, F):
                if lab not in class_to_idx:
                    continue
                normed = np.zeros_like(w, dtype=np.float32)
                for c in range(cfg.CHANNELS):
                    ch = w[:, c]
                    normed[:, c] = (ch - ch.mean()) / (ch.std() + 1e-8)
                normed = np.clip(normed, -10, 10)
                T   = cfg.WINDOW_SIZE
                seg = (normed[:T] if normed.shape[0] >= T
                       else np.pad(normed, ((0, T-normed.shape[0]), (0,0))))
                self.entries.append((
                    pid, seg, time_features(int(f)),
                    int(class_to_idx[lab]), int(f),
                ))

            if (pi+1) % 10 == 0 or (pi+1) == len(pid_list):
                print(f"    Loaded {pi+1}/{len(pid_list)} subj — "
                      f"{len(self.entries):,} windows")

    @staticmethod
    def _make_patches(seg, patch_len):
        T, C = seg.shape
        n_p  = T // patch_len
        seg  = seg[:n_p * patch_len]
        return (seg.reshape(n_p, patch_len, C)
                   .transpose(2, 0, 1)
                   .astype(np.float32))

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        pid, seg, tfeat, label, first_ns = self.entries[idx]
        if self.is_train and CC.C5_FREQ_AUGMENTATION:
            seg = freq_augment(seg)
        patches_list = [
            torch.from_numpy(self._make_patches(seg, pl))
            for pl in self.patch_lens
        ]
        return (patches_list,
                torch.from_numpy(tfeat),
                torch.tensor(label, dtype=torch.long),
                pid,
                torch.tensor(first_ns, dtype=torch.long),
                torch.from_numpy(seg.astype(np.float32)))


def _collate(batch):
    patches_lists, times, labels, pids, first_nss, segs = zip(*batch)
    n_scales = len(patches_lists[0])
    patches_stacked = [
        torch.stack([b[s] for b in patches_lists])
        for s in range(n_scales)
    ]
    return (patches_stacked,
            torch.stack(times),
            torch.stack(labels),
            list(pids),
            torch.stack(first_nss),
            torch.stack(segs))


def make_loader(pid_list, shuffle=False, is_train=False):
    ds = WindowDataset(pid_list, cfg.PROC_DIR, class_to_idx,
                       is_train=is_train)
    dl = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=shuffle,
                    num_workers=0, pin_memory=GPU, collate_fn=_collate)
    return ds, dl


# =============================================================================
# Shared primitives
# =============================================================================
class ZCRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.g   = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        x0 = x - x.mean(-1, keepdim=True)
        return (x0 / x0.pow(2).mean(-1, keepdim=True)
                              .add(self.eps).sqrt()) * self.g


class StochasticDepth(nn.Module):
    def __init__(self, layer, survival_prob):
        super().__init__()
        self.layer = layer
        self.p     = survival_prob

    def forward(self, x, *a, **kw):
        if not self.training or self.p >= 1.0:
            return self.layer(x, *a, **kw)
        return x if random.random() > self.p else self.layer(x, *a, **kw)


# =============================================================================
# [C1] Patch embeddings (unchanged from v3)
# =============================================================================
class DualDomainPatchEmbed(nn.Module):
    def __init__(self, patch_len, channels, d):
        super().__init__()
        in_dim   = patch_len * channels
        freq_dim = (patch_len // 2 + 1) * channels
        self.time_proj = nn.Linear(in_dim, d)
        self.freq_proj = nn.Linear(freq_dim, d)
        self.gate_w    = nn.Parameter(torch.zeros(d))

    def forward(self, patches):
        B, C, NP, PL = patches.shape
        x_t   = patches.permute(0,2,1,3).reshape(B, NP, C*PL)
        t_emb = self.time_proj(x_t)
        x_f   = patches.permute(0,2,3,1)
        mag   = torch.fft.rfft(x_f, dim=2).abs().reshape(B, NP, -1)
        f_emb = self.freq_proj(mag)
        g     = torch.sigmoid(self.gate_w)
        return g * t_emb + (1 - g) * f_emb


class SimplePatchEmbed(nn.Module):
    def __init__(self, patch_len, channels, d):
        super().__init__()
        self.proj = nn.Linear(patch_len * channels, d)

    def forward(self, patches):
        B, C, NP, PL = patches.shape
        return self.proj(patches.permute(0,2,1,3).reshape(B, NP, C*PL))


# =============================================================================
# [L1] HarmonicTimeCond  — replaces CircadianBias
#
# CircadianBias in v3: Linear(5,64) + Linear(64, N_patches*64) = ~499 K params
# Motivation for that design: patch-specific time conditioning.
# However, time features are window-level (identical for every patch in a
# window), so broadcasting a single D-dim projection is architecturally
# equivalent and saves 99.9 % of those parameters.
# =============================================================================
class HarmonicTimeCond(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(5, d)  # 5*64+64 = 384 params

    def forward(self, times, n_patches: int):
        # (B, 5) → (B, D) → (B, 1, D) broadcast → (B, N_patches, D)
        return self.proj(times).unsqueeze(1).expand(-1, n_patches, -1)


# =============================================================================
# [L3] DepthConvMixer  — replaces GatedDeltaNet
#
# GatedDeltaNet has 10+ sub-modules including 3 separate Q/K/V depthwise
# convolutions plus alpha/beta gating projections (~26 K params/layer).
# DepthConvMixer uses a single depthwise conv for local temporal mixing and
# a SwiGLU FFN for channel projection (~19 K params/layer at D=64).
# Local convolution is empirically sufficient for 120-patch wrist HAR windows
# (cf. HARMamba, BabyMamba-HAR 2024-25).
# =============================================================================
class DepthConvMixer(nn.Module):
    def __init__(self, d, kernel_size=7, dropout=0.1):
        super().__init__()
        # local temporal mixing
        self.norm1   = ZCRMSNorm(d)
        self.dw_conv = nn.Conv1d(d, d, kernel_size,
                                 padding=kernel_size // 2, groups=d)
        # SwiGLU channel mixing  (hidden = 3/2 * d, no bias → fewer params)
        hidden = int(d * 3 / 2)
        self.norm2 = ZCRMSNorm(d)
        self.w1    = nn.Linear(d, hidden * 2, bias=False)  # gate + value
        self.w2    = nn.Linear(hidden, d,     bias=False)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x):
        # depthwise conv (local)
        h = self.norm1(x)
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(h)
        # SwiGLU (channel)
        h         = self.norm2(x)
        gate, val = self.w1(h).chunk(2, dim=-1)
        x         = x + self.drop(self.w2(F.silu(gate) * val))
        return x


# =============================================================================
# [C2] Skip aggregation (unchanged from v3)
# =============================================================================
class SkipAggregation(nn.Module):
    def __init__(self, d, n_layers):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(n_layers) / n_layers)
        self.proj    = nn.Sequential(nn.Linear(d, d), nn.SiLU())

    def forward(self, hiddens):
        w   = torch.softmax(self.weights, dim=0)
        agg = sum(w[i] * hiddens[i] for i in range(len(hiddens)))
        return self.proj(agg)


# =============================================================================
# [L6] ActivityGate  — sparse patch selection
#
# Scores every patch token with a single linear (64 params) and keeps the
# top-K tokens (K = keep_ratio * N_patches) in their original temporal order.
# Reduces the token sequence fed to GatedAttention, cutting its O(N^2) cost.
# Original position indices are returned so RoPE uses the correct encodings.
# =============================================================================
class ActivityGate(nn.Module):
    def __init__(self, d, keep_ratio=0.75):
        super().__init__()
        self.keep_ratio = keep_ratio
        self.score_proj = nn.Linear(d, 1)  # 64 + 1 = 65 params

    def forward(self, x):
        """
        x       : (B, N, D)
        returns : x_sparse (B, K, D),  idx (B, K) original positions
        """
        B, N, D = x.shape
        K       = max(1, int(N * self.keep_ratio))
        scores  = self.score_proj(x).squeeze(-1)          # (B, N)
        _, topk = scores.topk(K, dim=1)
        idx     = topk.sort(dim=1).values                 # keep temporal order
        x_sparse = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, D))
        return x_sparse, idx


# =============================================================================
# [L5] GatedAttention with Flash Attention
#
# Uses torch.nn.functional.scaled_dot_product_attention (PyTorch ≥ 2.0) which
# automatically dispatches to FlashAttention-2 kernels when available.
# RoPE is applied using the original position indices from ActivityGate so
# positional information is preserved after token pruning.
# =============================================================================
def precompute_freqs(dim, n_tok, theta=10000.0):
    assert dim % 2 == 0
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t     = torch.arange(n_tok)
    return torch.polar(torch.ones(n_tok, dim // 2),
                       torch.outer(t, freqs))


def apply_rope(q, k, freqs):
    """Standard RoPE for full sequence (no gating)."""
    B, H, N, D = q.shape
    d2  = D // 2
    f   = freqs[:N].to(q.device).view(1, 1, N, d2)
    q_  = torch.view_as_complex(q.float().contiguous().view(B, H, N, d2, 2))
    k_  = torch.view_as_complex(k.float().contiguous().view(B, H, N, d2, 2))
    return (torch.view_as_real(q_ * f).view(B, H, N, D).type_as(q),
            torch.view_as_real(k_ * f).view(B, H, N, D).type_as(k))


def apply_rope_indexed(q, k, freqs, idx):
    """
    RoPE using the original position indices from ActivityGate.
    idx : (B, K) integer tensor of original positions.
    """
    B, H, K, D = q.shape
    d2 = D // 2
    # Gather per-sample freqs: freqs[idx] → (B, K, d2) complex
    f  = freqs.to(q.device)[idx]            # (B, K, d2)
    f  = f.unsqueeze(1)                     # (B, 1, K, d2)
    q_ = torch.view_as_complex(q.float().contiguous().view(B, H, K, d2, 2))
    k_ = torch.view_as_complex(k.float().contiguous().view(B, H, K, d2, 2))
    return (torch.view_as_real(q_ * f).view(B, H, K, D).type_as(q),
            torch.view_as_real(k_ * f).view(B, H, K, D).type_as(k))


class GatedAttention(nn.Module):
    def __init__(self, d, n_heads=2, dropout=0.1):
        super().__init__()
        assert d % n_heads == 0 and (d // n_heads) % 2 == 0
        self.h      = n_heads
        self.dh     = d // n_heads
        self.norm   = ZCRMSNorm(d)
        self.qkv    = nn.Linear(d, 3 * d)
        self.out    = nn.Linear(d, d)
        self.gate   = nn.Linear(d, d)
        self.drop_p = dropout

    def forward(self, x, freqs, idx=None):
        """
        x     : (B, N, D)
        freqs : pre-computed RoPE frequencies
        idx   : (B, N) original position indices (from ActivityGate); None = full seq
        """
        h = self.norm(x)
        B, N, D = h.shape
        qkv = self.qkv(h).reshape(B, N, 3, self.h, self.dh).permute(0, 2, 1, 3, 4)
        q   = qkv[:, 0].transpose(1, 2)   # (B, h, N, dh)
        k   = qkv[:, 1].transpose(1, 2)
        v   = qkv[:, 2].transpose(1, 2)

        if idx is not None:
            q, k = apply_rope_indexed(q, k, freqs, idx)
        else:
            q, k = apply_rope(q, k, freqs)

        if CC.L5_FLASH_ATTENTION:
            # scaled_dot_product_attention dispatches to FlashAttention when avail
            y = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.drop_p if self.training else 0.0,
            )
        else:
            scale = math.sqrt(self.dh)
            score = (q @ k.transpose(-2, -1)) / scale
            attn  = F.dropout(torch.softmax(score, dim=-1),
                               p=self.drop_p, training=self.training)
            y     = attn @ v

        y = self.out(y.transpose(1, 2).contiguous().reshape(B, N, D))
        return x + torch.sigmoid(self.gate(h)) * y


# =============================================================================
# [L2] PerPatchMaskPred  — replaces ReconHead
#
# ReconHead in v3:  Linear(64,128) + Linear(128, 9000)  = ~1.17 M params
# Reconstructing the full 9000-dim signal from the mean-pooled token z is
# architecturally unsound (spatial info is lost at pooling).
# PerPatchMaskPred predicts each patch's flattened values from its own token,
# producing a stronger local SSL signal with 240× fewer parameters.
# =============================================================================
class PerPatchMaskPred(nn.Module):
    def __init__(self, d, patch_len, channels):
        super().__init__()
        self.proj = nn.Linear(d, patch_len * channels)   # 64*75 = 4 800 params

    def forward(self, x_seq):
        # x_seq : (B, N_patches, D)  → (B, N_patches, patch_len*channels)
        return self.proj(x_seq)


# =============================================================================
# PatchHAR-Lite  (v4)
# =============================================================================
class PatchHARLite(nn.Module):
    def __init__(self):
        super().__init__()
        d  = cfg.D_MODEL
        NP = cfg.N_PATCHES

        # --- patch embedding ---
        self.patch_lens = (cfg.PATCH_LENS_MULTI if CC.C4_MULTISCALE_PATCHING
                           else [cfg.PATCH_LEN])
        EmbCls = DualDomainPatchEmbed if CC.C1_DUAL_DOMAIN_EMBEDDING \
                 else SimplePatchEmbed
        self.patch_embeds = nn.ModuleList([
            EmbCls(pl, cfg.CHANNELS, d) for pl in self.patch_lens])
        if CC.C4_MULTISCALE_PATCHING and len(self.patch_lens) > 1:
            self.scale_fusion = nn.Linear(d * len(self.patch_lens), d)
        else:
            self.scale_fusion = None

        # --- [L1] time conditioning ---
        if CC.L1_HARMONIC_TIME_COND:
            self.time_cond = HarmonicTimeCond(d)
        else:
            self.time_cond = nn.Sequential(
                nn.Linear(5, d), nn.ReLU(), nn.Dropout(0.1))

        self.input_norm = nn.LayerNorm(d)

        # --- [L3] DepthConvMixer backbone with optional [C8] stochastic depth ---
        raw_layers = [DepthConvMixer(d, kernel_size=7, dropout=cfg.DROPOUT)
                      for _ in range(cfg.N_LAYERS)]
        if CC.C8_STOCHASTIC_DEPTH:
            survival = [1.0 - (i / cfg.N_LAYERS) * cfg.SD_DROP_MAX
                        for i in range(cfg.N_LAYERS)]
            self.mixer_layers = nn.ModuleList([
                StochasticDepth(l, p) for l, p in zip(raw_layers, survival)])
        else:
            self.mixer_layers = nn.ModuleList(raw_layers)

        # --- [C2] skip aggregation ---
        if CC.C2_CALANET_SKIP_AGG:
            self.skip_agg = SkipAggregation(d, cfg.N_LAYERS)

        # --- [L6] activity gate ---
        if CC.L6_ACTIVITY_GATE:
            self.activity_gate = ActivityGate(d, keep_ratio=cfg.KEEP_RATIO)

        # --- [L5] gated attention (Flash) ---
        self.attn = GatedAttention(d, n_heads=cfg.N_HEADS, dropout=cfg.DROPOUT)

        # --- final SwiGLU FFN  ([L4]: replaces dual SoftMoE) ---
        if CC.L4_REMOVE_MOE:
            hidden = int(d * 3 / 2)
            self.ffn_norm = ZCRMSNorm(d)
            self.ffn_w1   = nn.Linear(d, hidden * 2, bias=False)
            self.ffn_w2   = nn.Linear(hidden, d,     bias=False)
            self.ffn_drop = nn.Dropout(cfg.DROPOUT)
        else:
            # fallback: keep one SoftMoE (2 experts) if L4 disabled
            self.moe = SoftMoE(d, 2 * d, n_experts=2, dropout=cfg.DROPOUT)

        # --- RoPE frequencies (registered buffer, no grad) ---
        self.register_buffer("freqs", precompute_freqs(d // cfg.N_HEADS, NP))

        # --- [C6] learnable temperature ---
        if CC.C6_LABEL_SMOOTH_TEMP:
            self.log_tau = nn.Parameter(torch.zeros(1))

        # --- [L2] per-patch mask prediction ---
        if CC.L2_PER_PATCH_MASK_PRED:
            self.recon_head = PerPatchMaskPred(d, cfg.PATCH_LEN, cfg.CHANNELS)

        # --- [C7] prototype memory ---
        if CC.C7_PROTOTYPE_MEMORY:
            self.register_buffer("prototypes", torch.zeros(NUM_CLASSES, d))
            self.proto_filled = False

        # --- classification head ---
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(d, d // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d // 2, NUM_CLASSES),
        )

    # ------------------------------------------------------------------
    def _embed(self, patches_list):
        NP = cfg.N_PATCHES
        if CC.C4_MULTISCALE_PATCHING and len(patches_list) > 1:
            embs = []
            for embed, patches in zip(self.patch_embeds, patches_list):
                e = embed(patches)
                e = F.interpolate(e.permute(0, 2, 1), size=NP,
                                  mode="linear", align_corners=False
                                  ).permute(0, 2, 1)
                embs.append(e)
            return self.scale_fusion(torch.cat(embs, dim=-1))
        return self.patch_embeds[0](patches_list[0])

    # ------------------------------------------------------------------
    def _encode(self, patches_list, times):
        """Returns (x_seq_full, z_pool, hiddens)."""
        x  = self._embed(patches_list)                    # (B, NP, D)
        NP = x.shape[1]

        if CC.L1_HARMONIC_TIME_COND:
            x = x + self.time_cond(times, NP)
        else:
            x = x + self.time_cond(times).unsqueeze(1)

        x = self.input_norm(x)

        hiddens = []
        for layer in self.mixer_layers:
            x = layer(x)
            hiddens.append(x)

        if CC.C2_CALANET_SKIP_AGG:
            x = x + self.skip_agg(hiddens)

        # keep x_full for per-patch reconstruction target
        x_full = x

        # [L6] sparse patch selection before attention
        gate_idx = None
        if CC.L6_ACTIVITY_GATE and (self.training and cfg.GATE_TRAIN
                                    or not self.training):
            x, gate_idx = self.activity_gate(x)

        x = self.attn(x, self.freqs, idx=gate_idx)

        if CC.L4_REMOVE_MOE:
            h         = self.ffn_norm(x)
            gate, val = self.ffn_w1(h).chunk(2, dim=-1)
            x         = x + self.ffn_drop(self.ffn_w2(F.silu(gate) * val))
        else:
            x = x + self.moe(x)

        z = x.mean(1)                                     # (B, D)
        return x_full, z, hiddens

    # ------------------------------------------------------------------
    def forward(self, patches_list, times, return_embedding=False):
        x_full, z, _ = self._encode(patches_list, times)

        if return_embedding:
            return z

        # [L2] per-patch reconstruction (training only)
        recon = None
        if CC.L2_PER_PATCH_MASK_PRED and self.training:
            recon = self.recon_head(x_full)               # (B, NP, PL*C)

        logits = self.head(z)

        if CC.C6_LABEL_SMOOTH_TEMP:
            tau    = torch.exp(self.log_tau).clamp(0.5, 2.0)
            logits = logits / tau

        if CC.C7_PROTOTYPE_MEMORY and not self.training and self.proto_filled:
            z_n    = F.normalize(z, dim=-1)
            pr_n   = F.normalize(self.prototypes, dim=-1)
            logits = ((1 - cfg.PROTO_ALPHA) * logits +
                      cfg.PROTO_ALPHA * (z_n @ pr_n.T))

        return logits, recon

    # ------------------------------------------------------------------
    @torch.no_grad()
    def update_prototypes(self, embeddings, labels):
        m = cfg.PROTO_MOMENTUM
        for k in range(NUM_CLASSES):
            mask = (labels == k)
            if mask.sum() == 0:
                continue
            mean = embeddings[mask].mean(0)
            if self.proto_filled:
                self.prototypes[k] = m * self.prototypes[k] + (1 - m) * mean
            else:
                self.prototypes[k] = mean
        self.proto_filled = True


# =============================================================================
# Fallback SoftMoE (used only when L4 is disabled)
# =============================================================================
class SoftMoE(nn.Module):
    def __init__(self, d, hidden, n_experts=2, dropout=0.1):
        super().__init__()
        self.router  = nn.Linear(d, n_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d, hidden), nn.SiLU(),
                          nn.Dropout(dropout),  nn.Linear(hidden, d))
            for _ in range(n_experts)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        w = torch.softmax(self.router(x), dim=-1)
        s = torch.stack([e(x) for e in self.experts], dim=-2)
        return self.drop((w.unsqueeze(-1) * s).sum(-2))


# =============================================================================
# Training utilities
# =============================================================================
def compute_class_weights(ds: WindowDataset) -> torch.Tensor:
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for e in ds.entries:
        counts[e[3]] += 1
    w = np.clip(counts.max() / np.clip(counts, 1, None), 1.0, 10.0)
    w = torch.tensor(w, dtype=torch.float32)
    return w / w.sum() * NUM_CLASSES


def manifold_mixup(z, labels, alpha=0.2):
    if alpha <= 0:
        return z, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(z.size(0), device=z.device)
    return lam * z + (1 - lam) * z[idx], labels, labels[idx], lam


def raw_mixup(patches_list, times, labels, alpha=0.2):
    if alpha <= 0:
        return patches_list, times, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(labels.size(0), device=labels.device)
    mixed = [lam * p + (1 - lam) * p[idx] for p in patches_list]
    return mixed, lam * times + (1 - lam) * times[idx], labels, labels[idx], lam


def tc_loss(logits):
    if logits.size(0) < 2:
        return logits.new_zeros(1).squeeze()
    p = F.softmax(logits[:-1], dim=-1)
    q = F.softmax(logits[1:],  dim=-1)
    return 0.5 * (F.kl_div(q.log(), p, reduction="batchmean") +
                  F.kl_div(p.log(), q, reduction="batchmean"))


def per_patch_recon_loss(recon, raw_segs):
    """
    recon    : (B, NP, PL*C)  — model predictions
    raw_segs : (B, T, C)      — normalised input signal

    Reshape target to (B, NP, PL*C) and compute MSE per patch.
    """
    B, T, C = raw_segs.shape
    NP = cfg.N_PATCHES
    PL = cfg.PATCH_LEN
    target = (raw_segs[:, :NP * PL, :]
              .reshape(B, NP, PL, C)
              .reshape(B, NP, PL * C))          # (B, NP, PL*C)
    return F.mse_loss(recon, target.detach())


class SmoothCE(nn.Module):
    def __init__(self, weight=None, smoothing=0.0):
        super().__init__()
        self.smoothing = smoothing
        self.weight    = weight

    def forward(self, logits, labels):
        K    = logits.size(-1)
        eps  = self.smoothing
        with torch.no_grad():
            soft = torch.full_like(logits, eps / (K - 1))
            soft.scatter_(-1, labels.unsqueeze(-1), 1.0 - eps)
        log_prob = F.log_softmax(logits, dim=-1)
        loss = -(soft * log_prob).sum(-1)
        if self.weight is not None:
            loss = loss * self.weight.to(logits.device)[labels]
        return loss.mean()


# =============================================================================
# [L7] Knowledge Distillation helpers
# =============================================================================
def distillation_loss(student_logits, teacher_logits, labels,
                      criterion, T=4.0, alpha=0.5):
    """
    Combines hard CE loss with soft KD loss (Hinton et al. 2015).
    T     : temperature for softening teacher distribution.
    alpha : weight of soft (KD) loss; (1-alpha) weights the hard CE loss.
    """
    hard = criterion(student_logits, labels)
    soft = F.kl_div(
        F.log_softmax(student_logits / T, dim=-1),
        F.softmax(teacher_logits / T,   dim=-1).detach(),
        reduction="batchmean",
    ) * (T ** 2)
    return alpha * soft + (1 - alpha) * hard


def load_teacher(path: str | None) -> nn.Module | None:
    """
    Load a frozen PatchHARv3 checkpoint as KD teacher.
    Returns None if no path is given or loading fails.
    """
    if not CC.L7_KNOWLEDGE_DISTILL or path is None:
        return None
    try:
        # Import v3 model — expects patchhar_v3_cv (the submitted paper's script)
        import importlib.util, sys
        v3_path = Path(path).parent / "Capture_24_best.py"
        if v3_path.exists():
            spec = importlib.util.spec_from_file_location("patchhar_v3", v3_path)
            v3_mod = importlib.util.module_from_spec(spec)
            sys.modules["patchhar_v3"] = v3_mod
            spec.loader.exec_module(v3_mod)
            teacher = v3_mod.PatchHARv3().to(device)
        else:
            print("  [KD] Capture_24_best.py not found beside teacher weights — "
                  "KD disabled.")
            return None
        state = torch.load(path, map_location=device, weights_only=False)
        teacher.load_state_dict(state, strict=False)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"  [KD] Teacher loaded from {path}")
        return teacher
    except Exception as e:
        print(f"  [KD] Failed to load teacher: {e} — KD disabled.")
        return None


# =============================================================================
# Reporting — colour palette, helpers, figure functions
# =============================================================================
WONG = dict(blue="#0072B2", orange="#E69F00", green="#009E73",
            red="#D55E00", purple="#CC79A7", sky="#56B4E9",
            yellow="#F0E442", black="#000000")
_PAL = [WONG["blue"], WONG["orange"], WONG["green"], WONG["red"],
        WONG["purple"], WONG["sky"], WONG["yellow"], WONG["black"]]


def _save(fig, fname, out_dir):
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{fname}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}.{{pdf,png}}")


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (equal-width bins)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    corrects    = (predictions == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece   = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(corrects[mask].mean() - confidences[mask].mean())
    return float(ece)


def fig_training_curves(history: list, fold_out: Path, fold_idx: int):
    epochs = [h["epoch"]     for h in history]
    losses = [h["loss"]      for h in history]
    f1s    = [h["val_f1"]    for h in history]
    kaps   = [h["val_kappa"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(epochs, losses, color=WONG["blue"], lw=1.8)
    axes[0].set(xlabel="Epoch", ylabel="Train Loss",
                title=f"Fold {fold_idx} — Training Loss")
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, f1s,  color=WONG["orange"], lw=1.8, label="Val F1")
    axes[1].plot(epochs, kaps, color=WONG["green"],  lw=1.8, label="Val κ")
    axes[1].set(xlabel="Epoch", ylabel="Score",
                title=f"Fold {fold_idx} — Validation Metrics")
    axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, f"fig02_training_curves_fold{fold_idx}", fold_out)


def fig_confusion_matrix(yt: np.ndarray, yp: np.ndarray, classes: list,
                          out_dir: Path, fname: str):
    cm   = confusion_matrix(yt, yp)
    norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(1)
    n    = len(classes)
    fig, ax = plt.subplots(figsize=(max(5, n * 0.75 + 1), max(4, n * 0.75)))
    im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(n))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(classes, fontsize=8)
    ax.set(xlabel="Predicted", ylabel="True",
           title=fname.replace("_", " ").title())
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    fig.tight_layout()
    _save(fig, fname, out_dir)


def fig_per_class_f1(yt: np.ndarray, yp: np.ndarray, classes: list,
                      out_dir: Path, fname: str):
    prec, rec, f1, _ = precision_recall_fscore_support(
        yt, yp, labels=list(range(len(classes))), zero_division=0)
    x = np.arange(len(classes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(6, len(classes) * 0.6 + 1), 4))
    ax.bar(x - w, prec, w, label="Precision", color=WONG["blue"])
    ax.bar(x,     rec,  w, label="Recall",    color=WONG["orange"])
    ax.bar(x + w, f1,   w, label="F1",        color=WONG["green"])
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set(ylim=(0, 1.05), ylabel="Score", title=fname.replace("_", " ").title())
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, fname, out_dir)


def fig_per_participant_f1(yt: np.ndarray, yp: np.ndarray, pids: list,
                            classes: list, out_dir: Path, fname: str):
    pid_arr   = np.array(pids)
    unique_ps = sorted(set(pids))
    scores    = []
    for pid in unique_ps:
        m = pid_arr == pid
        if m.sum() == 0:
            continue
        s = float(f1_score(yt[m], yp[m], average="macro", zero_division=0))
        scores.append((pid, s))
    if not scores:
        return
    scores.sort(key=lambda x: x[1])
    ps, fs = zip(*scores)
    fig, ax = plt.subplots(figsize=(6, max(4, len(ps) * 0.22 + 1)))
    colors  = [WONG["green"] if s >= 0.7 else
               WONG["orange"] if s >= 0.5 else WONG["red"] for s in fs]
    ax.barh(range(len(ps)), fs, color=colors)
    ax.set_yticks(range(len(ps)))
    ax.set_yticklabels(ps, fontsize=7)
    ax.axvline(float(np.mean(fs)), color="black", lw=1.2, ls="--",
               label=f"mean={np.mean(fs):.3f}")
    ax.set(xlim=(0, 1.05), xlabel="Macro-F1",
           title=fname.replace("_", " ").title())
    ax.legend(fontsize=9); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save(fig, fname, out_dir)


def fig_reliability(probs: np.ndarray, labels: np.ndarray,
                     out_dir: Path, fname: str, n_bins: int = 15) -> float:
    ece         = compute_ece(probs, labels, n_bins)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    corrects    = (predictions == labels).astype(float)
    bin_edges   = np.linspace(0, 1, n_bins + 1)
    mids        = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_accs    = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        bin_accs.append(float(corrects[mask].mean()) if mask.sum() > 0 else 0.0)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.bar(mids, bin_accs, width=1 / n_bins * 0.9,
           color=WONG["blue"], alpha=0.7, label="Accuracy")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    ax.set(xlim=(0, 1), ylim=(0, 1.05),
           xlabel="Confidence", ylabel="Accuracy",
           title=f"Reliability — ECE={ece:.4f}")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, fname, out_dir)
    return ece


def fig_embedding_umap(embeddings: np.ndarray, labels: np.ndarray,
                        classes: list, out_dir: Path, fname: str):
    n_cls  = len(classes)
    colors = (_PAL * math.ceil(n_cls / len(_PAL)))[:n_cls]
    if _HAS_UMAP:
        reducer = _umap_mod.UMAP(n_components=2, random_state=42,
                                  n_neighbors=30, min_dist=0.1)
        proj    = reducer.fit_transform(embeddings)
        method  = "UMAP"
    else:
        from sklearn.manifold import TSNE
        n_s    = min(3000, len(embeddings))
        idx    = np.random.default_rng(42).choice(len(embeddings), n_s, replace=False)
        proj   = TSNE(n_components=2, random_state=42,
                      perplexity=30).fit_transform(embeddings[idx])
        labels = labels[idx]
        method = "t-SNE"
    fig, ax = plt.subplots(figsize=(7, 6))
    for k, cls in enumerate(classes):
        m = labels == k
        ax.scatter(proj[m, 0], proj[m, 1], c=colors[k],
                   s=6, alpha=0.55, label=cls, rasterized=True)
    ax.set(title=f"{method} of test embeddings",
           xlabel=f"{method}-1", ylabel=f"{method}-2")
    ax.legend(fontsize=7, markerscale=2,
              bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    _save(fig, fname, out_dir)


def fig_cv_fold_summary(fold_metrics_list: list, out_dir: Path):
    metrics_keys = ["macro_f1", "kappa", "mcc", "accuracy"]
    labels_map   = {"macro_f1": "Macro-F1", "kappa": "κ",
                    "mcc": "MCC", "accuracy": "Accuracy"}
    folds = [m["fold"] for m in fold_metrics_list]
    x     = np.arange(len(folds))
    fig, axes = plt.subplots(1, len(metrics_keys),
                              figsize=(3.5 * len(metrics_keys), 4), sharey=False)
    for ax, key in zip(axes, metrics_keys):
        vals = [m[key] for m in fold_metrics_list]
        bars = ax.bar(x, vals, color=WONG["blue"], alpha=0.8)
        ax.axhline(float(np.mean(vals)), color=WONG["red"], lw=1.5, ls="--",
                   label=f"μ={np.mean(vals):.3f}")
        ax.set_xticks(x)
        ax.set_xticklabels([f"F{f}" for f in folds], fontsize=9)
        ax.set(ylim=(max(0.0, min(vals) - 0.10), 1.0),
               ylabel=labels_map[key], title=labels_map[key])
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    fig.suptitle("PatchHAR-Lite — Per-Fold CV Results", fontsize=11, y=1.01)
    fig.tight_layout()
    _save(fig, "fig_cv_fold_summary", out_dir)

    csv_path   = out_dir / "cv_fold_metrics.csv"
    fieldnames = ["fold"] + metrics_keys + ["ece", "training_time_s"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for m in fold_metrics_list:
            w.writerow({k: m.get(k, "") for k in fieldnames})
    print(f"  CV summary CSV: cv_fold_metrics.csv")


def fig_compute_summary(compute_stats: dict, out_dir: Path):
    groups = [
        ("Architecture", ["n_trainable_parameters", "d_model", "n_heads", "n_layers",
                          "window_size", "patch_len", "n_patches", "channels",
                          "keep_ratio"]),
        ("CV Setup",     ["n_folds", "batch_size", "epochs_max", "lr",
                          "label_smoothing", "early_stop_patience"]),
        ("Training",     ["epochs_trained_mean", "training_time_s_total",
                          "mixup_alpha", "recon_lambda", "proto_momentum"]),
        ("CV Results",   ["cv_macro_f1_mean", "cv_macro_f1_std",
                          "cv_kappa_mean", "cv_kappa_std",
                          "cv_mcc_mean", "cv_mcc_std",
                          "cv_accuracy_mean", "cv_accuracy_std",
                          "cv_ece_mean", "cv_ece_std"]),
        ("Pooled",       ["pooled_macro_f1", "pooled_kappa",
                          "pooled_accuracy", "pooled_ece"]),
        ("Hardware",     ["device", "gpu_name", "total_subjects",
                          "total_wall_clock_s"]),
    ]
    rows = []
    for group, keys in groups:
        first = True
        for k in keys:
            if k not in compute_stats:
                continue
            rows.append((group if first else "",
                         k.replace("_", " ").capitalize(),
                         str(compute_stats[k])))
            first = False

    fig, ax = plt.subplots(figsize=(9, max(4.5, len(rows) * 0.30 + 1.2)))
    ax.axis("off")
    tbl = ax.table(cellText=[[g, m, v] for g, m, v in rows],
                   colLabels=["Group", "Metric", "Value"],
                   cellLoc="left", loc="center",
                   colWidths=[0.22, 0.48, 0.30])
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1, 1.25)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(WONG["blue"])
            cell.set_text_props(color="white", fontweight="bold")
        else:
            if c == 0 and rows[r - 1][0]:
                cell.set_facecolor("#E5EDF5")
                cell.set_text_props(fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#F7F9FB")
            cell.set_edgecolor("#CCCCCC")
    ax.set_title("PatchHAR-Lite v4 — Computational Profile", fontsize=10, pad=10)
    fig.tight_layout()
    _save(fig, "fig11_compute_summary", out_dir)


def export_latex_table(compute_stats: dict, out_dir: Path):
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{Computational profile of PatchHAR-Lite v4.}",
             r"\label{tab:compute_profile}",
             r"\begin{tabular}{ll}", r"\toprule",
             r"\textbf{Metric} & \textbf{Value} \\", r"\midrule"]
    for k, v in compute_stats.items():
        key_str = k.replace("_", " ").capitalize().replace("&", r"\&")
        lines.append(f"{key_str} & {v} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path = out_dir / "latex_compute_table.tex"
    path.write_text("\n".join(lines))
    print(f"  LaTeX table: {path.name}")


# =============================================================================
# Metrics
# =============================================================================
def kappa(yt, yp):
    cm = confusion_matrix(yt, yp)
    n  = cm.sum()
    if n == 0:
        return 0.0
    po = np.trace(cm) / n
    pe = np.dot(cm.sum(1), cm.sum(0)) / (n * n)
    return float((po - pe) / (1 - pe)) if abs(1 - pe) > 1e-12 else 0.0


def mcc(yt, yp):
    cm = confusion_matrix(yt, yp).astype(float)
    n  = cm.sum()
    if n == 0:
        return 0.0
    s   = np.trace(cm)
    t   = cm.sum(1)
    p_  = cm.sum(0)
    num = s * n - np.sum(t * p_)
    den = math.sqrt(max(n ** 2 - np.sum(t ** 2), 0.0) *
                    max(n ** 2 - np.sum(p_ ** 2), 0.0))
    return float(num / den) if den > 0 else 0.0


# =============================================================================
# Training loop
# =============================================================================
def train_one_fold(model: PatchHARLite,
                   train_dl: DataLoader,
                   val_dl:   DataLoader,
                   class_w:  torch.Tensor,
                   save_path: Path,
                   fold_idx:  int,
                   teacher:   nn.Module | None = None) -> list:

    optimizer = optim.AdamW(model.parameters(),
                            lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.LR,
        steps_per_epoch=len(train_dl), epochs=cfg.EPOCHS,
        pct_start=0.10, anneal_strategy="cos")

    smooth_eps = cfg.LABEL_SMOOTH_EPS if CC.C6_LABEL_SMOOTH_TEMP else 0.0
    criterion  = SmoothCE(weight=class_w.to(device), smoothing=smooth_eps)

    try:
        scaler = torch.cuda.amp.GradScaler(enabled=GPU)
    except TypeError:
        from torch.cuda.amp import GradScaler as _GS
        scaler = _GS(enabled=GPU)

    best_score   = -1e9
    patience_ctr = 0
    history      = []
    t0_fold      = time.perf_counter()

    for epoch in range(cfg.EPOCHS):
        model.train()
        total_loss = 0.0

        for batch in train_dl:
            patches_list, times, labels, _, _, raw_segs = batch
            patches_list = [p.to(device).float() for p in patches_list]
            times        = times.to(device).float()
            labels       = labels.to(device).view(-1)
            raw_segs     = raw_segs.to(device).float()

            # [C9] Manifold Mixup in embedding space
            if CC.C9_MANIFOLD_MIXUP:
                with amp_ctx():
                    x_full, z_pool, _ = model._encode(patches_list, times)
                z_mix, la, lb, lam = manifold_mixup(
                    z_pool, labels, cfg.MIXUP_ALPHA)
                optimizer.zero_grad(set_to_none=True)
                with amp_ctx():
                    logits = model.head(z_mix)
                    if CC.C6_LABEL_SMOOTH_TEMP:
                        tau    = torch.exp(model.log_tau).clamp(0.5, 2.0)
                        logits = logits / tau

                    if CC.L7_KNOWLEDGE_DISTILL and teacher is not None:
                        with torch.no_grad():
                            t_logits, _ = teacher(patches_list, times)
                        loss = (lam * distillation_loss(
                                        logits, t_logits, la, criterion,
                                        T=cfg.KD_TEMPERATURE, alpha=cfg.KD_ALPHA)
                                + (1 - lam) * distillation_loss(
                                        logits, t_logits, lb, criterion,
                                        T=cfg.KD_TEMPERATURE, alpha=cfg.KD_ALPHA))
                    else:
                        loss = (lam * criterion(logits, la) +
                                (1 - lam) * criterion(logits, lb))

                    if cfg.TC_LAMBDA > 0:
                        loss = loss + cfg.TC_LAMBDA * tc_loss(logits)
                    if CC.L2_PER_PATCH_MASK_PRED:
                        recon = model.recon_head(x_full.detach())
                        loss  = loss + cfg.RECON_LAMBDA * per_patch_recon_loss(
                                    recon, raw_segs)
            else:
                patches_list, times, la, lb, lam = raw_mixup(
                    patches_list, times, labels, cfg.MIXUP_ALPHA)
                optimizer.zero_grad(set_to_none=True)
                with amp_ctx():
                    logits, recon = model(patches_list, times)

                    if CC.L7_KNOWLEDGE_DISTILL and teacher is not None:
                        with torch.no_grad():
                            t_logits, _ = teacher(patches_list, times)
                        loss = (lam * distillation_loss(
                                        logits, t_logits, la, criterion,
                                        T=cfg.KD_TEMPERATURE, alpha=cfg.KD_ALPHA)
                                + (1 - lam) * distillation_loss(
                                        logits, t_logits, lb, criterion,
                                        T=cfg.KD_TEMPERATURE, alpha=cfg.KD_ALPHA))
                    else:
                        loss = (lam * criterion(logits, la) +
                                (1 - lam) * criterion(logits, lb))

                    if cfg.TC_LAMBDA > 0:
                        loss = loss + cfg.TC_LAMBDA * tc_loss(logits)
                    if CC.L2_PER_PATCH_MASK_PRED and recon is not None:
                        loss = loss + cfg.RECON_LAMBDA * per_patch_recon_loss(
                                    recon, raw_segs)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_ok = (
                all(p.grad is None or torch.isfinite(p.grad).all()
                    for p in model.parameters())
                and torch.isfinite(loss))
            if grad_ok:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.MAX_GRAD_NORM)
                scaler.step(optimizer)
            else:
                optimizer.zero_grad(set_to_none=True)
            scaler.update()
            scheduler.step()
            if torch.isfinite(loss):
                total_loss += float(loss.item())

        # ── validation ────────────────────────────────────────────────────
        model.eval()
        vp, vt, embs_val, labs_val = [], [], [], []
        with torch.no_grad():
            for batch in val_dl:
                patches_list_v, times_v, labels_v, _, _, _ = batch
                pl_v = [p.to(device).float() for p in patches_list_v]
                tv   = times_v.to(device).float()
                if CC.C7_PROTOTYPE_MEMORY:
                    z         = model.forward(pl_v, tv, return_embedding=True)
                    logits, _ = model(pl_v, tv)
                    embs_val.append(z.cpu())
                    labs_val.append(labels_v)
                else:
                    logits, _ = model(pl_v, tv)
                vp.extend(logits.argmax(1).cpu().numpy())
                vt.extend(labels_v.numpy())

        if CC.C7_PROTOTYPE_MEMORY and embs_val:
            model.update_prototypes(
                torch.cat(embs_val).to(device),
                torch.cat(labs_val).to(device))

        vp  = np.array(vp)
        vt  = np.array(vt)
        f1  = float(f1_score(vt, vp, average="macro", zero_division=0))
        kap = kappa(vt, vp)
        avg = total_loss / max(1, len(train_dl))
        lr  = optimizer.param_groups[0]["lr"]

        print(f"    Epoch {epoch+1:02d}/{cfg.EPOCHS} | "
              f"lr={lr:.2e} | loss={avg:.4f} | "
              f"F1={f1:.4f} | κ={kap:.4f}")

        history.append({"epoch": epoch+1, "loss": round(avg, 6),
                        "val_f1": round(f1, 6), "val_kappa": round(kap, 6)})
        score = f1 + kap
        if score > best_score + 1e-6:
            best_score   = score
            patience_ctr = 0
            torch.save(model.state_dict(), save_path)
            print(f"      ✓ Fold {fold_idx} checkpoint saved (F1={f1:.4f})")
        else:
            patience_ctr += 1
            if patience_ctr >= cfg.EARLY_STOP_PATIENCE:
                print(f"    Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(
        torch.load(save_path, map_location=device, weights_only=False))
    return history, round(time.perf_counter() - t0_fold, 1)


# =============================================================================
# Evaluation
# =============================================================================
@torch.no_grad()
def evaluate_fold(model: PatchHARLite, test_dl: DataLoader):
    model.eval()
    all_pred, all_true = [], []
    all_probs, all_embs, all_pids = [], [], []
    for batch in test_dl:
        patches_list, times, labels, pids, _, _ = batch
        pl = [p.to(device).float() for p in patches_list]
        tv = times.to(device).float()
        logits, _ = model(pl, tv)
        embs      = model.forward(pl, tv, return_embedding=True)
        probs     = torch.softmax(logits, dim=1).cpu().numpy()
        all_pred.extend(logits.argmax(1).cpu().numpy())
        all_true.extend(labels.numpy())
        all_probs.append(probs)
        all_embs.append(embs.cpu().numpy())
        all_pids.extend(list(pids))

    yt        = np.array(all_true)
    yp        = np.array(all_pred)
    probs_arr = np.concatenate(all_probs, axis=0)
    embs_arr  = np.concatenate(all_embs,  axis=0)
    metrics = {
        "macro_f1": round(float(f1_score(yt, yp, average="macro",
                                         zero_division=0)), 4),
        "kappa":    round(kappa(yt, yp), 4),
        "mcc":      round(mcc(yt, yp), 4),
        "accuracy": round(float((yt == yp).mean()), 4),
        "ece":      round(compute_ece(probs_arr, yt), 4),
    }
    print(f"\n  Test  →  Macro-F1={metrics['macro_f1']:.4f} | "
          f"κ={metrics['kappa']:.4f} | "
          f"MCC={metrics['mcc']:.4f} | "
          f"Acc={metrics['accuracy']:.4f} | "
          f"ECE={metrics['ece']:.4f}")
    print(classification_report(yt, yp, target_names=CLASSES, zero_division=0))
    return metrics, yt.tolist(), yp.tolist(), probs_arr, embs_arr, all_pids


# =============================================================================
# Summary
# =============================================================================
def summarise(fold_metrics: list[dict]) -> dict:
    keys = ["macro_f1", "kappa", "mcc", "accuracy"]
    summ = {}
    print("\n" + "═" * 70)
    print("  PatchHAR-Lite — 5-FOLD CV SUMMARY")
    print("═" * 70)
    print(f"  {'Fold':>5}  {'F1':>8}  {'κ':>8}  {'MCC':>8}  {'Acc':>8}")
    print("  " + "-" * 62)
    for i, m in enumerate(fold_metrics):
        print(f"  {i:>5}  "
              f"{m['macro_f1']:>8.4f}  "
              f"{m['kappa']:>8.4f}  "
              f"{m['mcc']:>8.4f}  "
              f"{m['accuracy']:>8.4f}")
    print("  " + "-" * 62)
    for k in keys:
        vals = [m[k] for m in fold_metrics]
        summ[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std":  round(float(np.std(vals)),  4),
            "min":  round(float(np.min(vals)),  4),
            "max":  round(float(np.max(vals)),  4),
        }
    print(f"  {'Mean':>5}  "
          f"{summ['macro_f1']['mean']:>8.4f}  "
          f"{summ['kappa']['mean']:>8.4f}  "
          f"{summ['mcc']['mean']:>8.4f}  "
          f"{summ['accuracy']['mean']:>8.4f}")
    print(f"  {'±Std':>5}  "
          f"{summ['macro_f1']['std']:>8.4f}  "
          f"{summ['kappa']['std']:>8.4f}  "
          f"{summ['mcc']['std']:>8.4f}  "
          f"{summ['accuracy']['std']:>8.4f}")
    print("═" * 70)
    return summ


# =============================================================================
# Main
# =============================================================================
def main():
    print("=" * 70)
    print("  PatchHAR-Lite (v4) — 5-Fold Subject-wise CV (7:1:2)")
    print(f"  D_MODEL={cfg.D_MODEL} | N_LAYERS={cfg.N_LAYERS} | "
          f"N_HEADS={cfg.N_HEADS} | KEEP_RATIO={cfg.KEEP_RATIO}")
    print(f"  N_FOLDS={N_FOLDS}  |  Device={device}")
    print(f"  Teacher : {TEACHER_PATH or 'None (no KD)'}")
    print(f"  Output  : {cfg.OUTPUT_DIR}")
    print()
    print("  Active contributions (v4 / Lite):")
    for k, v in CC.__dict__.items():
        if k.startswith(("L", "C")) and not k.startswith("__"):
            print(f"    {'✓' if v else '✗'} {k}")
    print("=" * 70)

    teacher = load_teacher(TEACHER_PATH)

    folds_to_run = (
        [CV_FOLDS[FOLD_ONLY]] if FOLD_ONLY is not None
        else CV_FOLDS
    )

    all_fold_metrics  = []
    all_fold_history  = []
    all_true_global   = []
    all_pred_global   = []
    all_probs_global  = []
    all_embs_global   = []
    all_pids_global   = []
    t_wall            = time.perf_counter()

    for fold_info in folds_to_run:
        f          = fold_info["fold"]
        train_pids = fold_info["train"]
        val_pids   = fold_info["val"]
        test_pids  = fold_info["test"]

        print(f"\n{'─'*70}")
        print(f"  FOLD {f}  |  train={len(train_pids)}  "
              f"val={len(val_pids)}  test={len(test_pids)}")
        print(f"{'─'*70}")

        seed_everything(cfg.SEED + f)

        print(f"  Loading training data (fold {f}) …")
        train_ds, train_dl = make_loader(train_pids, shuffle=True,
                                         is_train=True)
        print(f"  Loading validation data (fold {f}) …")
        val_ds,   val_dl   = make_loader(val_pids, shuffle=False)
        print(f"  Loading test data (fold {f}) …")
        test_ds,  test_dl  = make_loader(test_pids, shuffle=False)
        print(f"  Windows — train={len(train_ds):,} | "
              f"val={len(val_ds):,} | test={len(test_ds):,}")

        if len(train_ds) == 0:
            print(f"  [WARN] No training data for fold {f}, skipping.")
            continue

        model    = PatchHARLite().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters : {n_params:,}")

        save_path = cfg.OUTPUT_DIR / f"lite_weights_fold{f}.pth"
        class_w   = compute_class_weights(train_ds)

        print(f"\n  ── Training fold {f} ──")
        history, train_time = train_one_fold(model, train_dl, val_dl, class_w,
                                             save_path, fold_idx=f, teacher=teacher)

        print(f"\n  ── Evaluation fold {f} ──")
        metrics, yt_list, yp_list, fold_probs, fold_embs, fold_pids = \
            evaluate_fold(model, test_dl)
        metrics["fold"]            = f
        metrics["n_train_subj"]    = len(train_pids)
        metrics["n_val_subj"]      = len(val_pids)
        metrics["n_test_subj"]     = len(test_pids)
        metrics["n_train_wins"]    = len(train_ds)
        metrics["n_val_wins"]      = len(val_ds)
        metrics["n_test_wins"]     = len(test_ds)
        metrics["n_params"]        = n_params
        metrics["training_time_s"] = train_time

        fold_out = cfg.OUTPUT_DIR / f"fold_{f}"
        fold_out.mkdir(parents=True, exist_ok=True)
        yt_f = np.array(yt_list); yp_f = np.array(yp_list)

        print(f"\n[Fold {f}] Saving per-fold figures …")
        fig_training_curves(history, fold_out, f)
        fig_confusion_matrix(yt_f, yp_f, CLASSES, fold_out,
                             fname=f"fig03_confusion_matrix_raw_fold{f}")
        fig_per_class_f1(yt_f, yp_f, CLASSES, fold_out,
                         fname=f"fig04_per_class_metrics_raw_fold{f}")
        fig_per_participant_f1(yt_f, yp_f, fold_pids, CLASSES, fold_out,
                               fname=f"fig08_per_participant_f1_fold{f}")
        fig_reliability(fold_probs, yt_f, fold_out,
                        fname=f"fig09_reliability_fold{f}")
        fig_embedding_umap(fold_embs, yt_f, CLASSES, fold_out,
                           fname=f"fig10_embedding_umap_fold{f}")

        all_fold_metrics.append(metrics)
        all_fold_history.append({"fold": f, "history": history})
        all_true_global.extend(yt_list)
        all_pred_global.extend(yp_list)
        all_probs_global.append(fold_probs)
        all_embs_global.append(fold_embs)
        all_pids_global.extend(fold_pids)

        del model, train_ds, val_ds, test_ds, train_dl, val_dl, test_dl
        if GPU:
            torch.cuda.empty_cache()

    if len(all_fold_metrics) == 0:
        print("No folds completed.")
        return

    summary = summarise(all_fold_metrics)

    yt_g        = np.array(all_true_global)
    yp_g        = np.array(all_pred_global)
    all_probs_g = np.concatenate(all_probs_global, axis=0)
    all_embs_g  = np.concatenate(all_embs_global,  axis=0)
    cm_g        = confusion_matrix(yt_g, yp_g).tolist()

    global_metrics = {
        "macro_f1": round(float(f1_score(yt_g, yp_g, average="macro",
                                         zero_division=0)), 4),
        "kappa":    round(kappa(yt_g, yp_g), 4),
        "mcc":      round(mcc(yt_g, yp_g), 4),
        "accuracy": round(float((yt_g == yp_g).mean()), 4),
        "ece":      round(compute_ece(all_probs_g, yt_g), 4),
    }
    print("\n  Global metrics (all test windows pooled across folds):")
    print(f"    F1={global_metrics['macro_f1']:.4f}  "
          f"κ={global_metrics['kappa']:.4f}  "
          f"MCC={global_metrics['mcc']:.4f}  "
          f"Acc={global_metrics['accuracy']:.4f}  "
          f"ECE={global_metrics['ece']:.4f}")
    print(classification_report(yt_g, yp_g,
                                 target_names=CLASSES, zero_division=0))

    print(f"\n{'='*60}\nGenerating cross-fold figures\n{'='*60}")
    fig_cv_fold_summary(all_fold_metrics, cfg.OUTPUT_DIR)
    fig_confusion_matrix(yt_g, yp_g, CLASSES, cfg.OUTPUT_DIR,
                         fname="fig03_confusion_matrix_pooled")
    fig_per_class_f1(yt_g, yp_g, CLASSES, cfg.OUTPUT_DIR,
                     fname="fig04_per_class_metrics_pooled")
    fig_per_participant_f1(yt_g, yp_g, all_pids_global, CLASSES, cfg.OUTPUT_DIR,
                           fname="fig08_per_participant_f1_pooled")
    ece_pooled = fig_reliability(all_probs_g, yt_g, cfg.OUTPUT_DIR,
                                 fname="fig09_reliability_pooled")
    fig_embedding_umap(all_embs_g, yt_g, CLASSES, cfg.OUTPUT_DIR,
                       fname="fig10_embedding_umap_pooled")

    def _cv_mean_std(key):
        vals = [m[key] for m in all_fold_metrics if key in m]
        if not vals:
            return 0.0, 0.0
        return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)

    epochs_list = []
    for h_entry in all_fold_history:
        epochs_list.append(len(h_entry["history"]))

    n_params_first = all_fold_metrics[0].get("n_params", 0)
    compute_profile = {
        "n_trainable_parameters": n_params_first,
        "d_model":                cfg.D_MODEL,
        "n_heads":                cfg.N_HEADS,
        "n_layers":               cfg.N_LAYERS,
        "window_size":            cfg.WINDOW_SIZE,
        "patch_len":              cfg.PATCH_LEN,
        "n_patches":              cfg.N_PATCHES,
        "channels":               cfg.CHANNELS,
        "keep_ratio":             cfg.KEEP_RATIO,
        "n_folds":                N_FOLDS,
        "batch_size":             cfg.BATCH_SIZE,
        "epochs_max":             cfg.EPOCHS,
        "lr":                     cfg.LR,
        "label_smoothing":        cfg.LABEL_SMOOTH_EPS,
        "early_stop_patience":    cfg.EARLY_STOP_PATIENCE,
        "mixup_alpha":            cfg.MIXUP_ALPHA,
        "recon_lambda":           cfg.RECON_LAMBDA,
        "proto_momentum":         cfg.PROTO_MOMENTUM,
        "epochs_trained_mean":    round(float(np.mean(epochs_list)), 1),
        "training_time_s_total":  round(sum(m.get("training_time_s", 0)
                                            for m in all_fold_metrics), 1),
        **{f"cv_{k}_mean": _cv_mean_std(k)[0] for k in
           ["macro_f1", "kappa", "mcc", "accuracy", "ece"]},
        **{f"cv_{k}_std":  _cv_mean_std(k)[1] for k in
           ["macro_f1", "kappa", "mcc", "accuracy", "ece"]},
        "pooled_macro_f1":        global_metrics["macro_f1"],
        "pooled_kappa":           global_metrics["kappa"],
        "pooled_accuracy":        global_metrics["accuracy"],
        "pooled_ece":             round(ece_pooled, 4),
        "device":                 str(device),
        "gpu_name":               torch.cuda.get_device_name(0) if GPU else "N/A",
        "total_subjects":         len(pids_all),
        "total_wall_clock_s":     round(time.perf_counter() - t_wall, 1),
    }

    fig_compute_summary(compute_profile, cfg.OUTPUT_DIR)
    export_latex_table(compute_profile, cfg.OUTPUT_DIR)

    active_contribs = {k: v for k, v in CC.__dict__.items()
                       if k.startswith(("L", "C")) and not k.startswith("__")}
    results = {
        "model":            "PatchHAR-Lite v4",
        "cv_summary":       summary,
        "global_metrics":   global_metrics,
        "global_cm":        cm_g,
        "classes":          CLASSES,
        "per_fold":         all_fold_metrics,
        "training_history": all_fold_history,
        "contributions":    active_contribs,
        "compute_profile":  compute_profile,
        "config": {
            "n_folds":        N_FOLDS,
            "split_ratio":    "7:1:2",
            "window_size":    cfg.WINDOW_SIZE,
            "patch_len":      cfg.PATCH_LEN,
            "n_patches":      cfg.N_PATCHES,
            "d_model":        cfg.D_MODEL,
            "n_heads":        cfg.N_HEADS,
            "n_layers":       cfg.N_LAYERS,
            "keep_ratio":     cfg.KEEP_RATIO,
            "kd_temperature": cfg.KD_TEMPERATURE,
            "kd_alpha":       cfg.KD_ALPHA,
            "dropout":        cfg.DROPOUT,
            "device":         str(device),
            "total_subjects": len(pids_all),
        },
    }
    out = cfg.OUTPUT_DIR / "cv_results_lite.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n  All results saved: {out}")

    print(f"\n{'='*60}")
    print(f"FINAL {N_FOLDS}-FOLD CV RESULTS")
    print(f"{'='*60}")
    for k, v in compute_profile.items():
        print(f"  {k:<50} {v}")
    print(f"\nAll outputs -> {cfg.OUTPUT_DIR}")
    print("=" * 60)
    print("  DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
