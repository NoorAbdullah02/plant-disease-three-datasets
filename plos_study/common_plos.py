"""Shared utilities for the PLOS ONE resubmission study.

Three datasets, all freshly downloaded via kagglehub and verified (MD5-based
exact-duplicate removal, PIL-based corruption check) before any training:

    plantvillage_15class/   emmarex/plantdisease on Kaggle, 15 classes, 20638 images
    corn_maize_4class/       smaranjitghose/corn-or-maize-leaf-disease-dataset, 4 classes, 4188 images
    mango_leafbd/            aryashah2k/mango-leaf-disease-dataset, 8 classes, 4000 images

Every run uses stratified K-fold cross-validation (K=5) instead of a single
fixed split, directly answering the PLOS editor's "single fixed split" concern
on the earlier submission. Exact duplicate images (identical MD5) are dropped
before splitting so no image can appear in both a train and a test fold.
"""
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parent
LOGS = REPO / "logs"
LOGS.mkdir(exist_ok=True)

DATA_ROOT = Path(os.environ.get("PLANT_DATA_ROOT", "/Research/Plant"))
DATASETS = {
    "plantvillage15": DATA_ROOT / "plantvillage_15class",
    "corn4": DATA_ROOT / "corn_maize_4class",
    "mango8": DATA_ROOT / "mango_leafbd",
}

IMG_SIZE, EPOCHS, WD, N_FOLDS, SPLIT_SEED = 224, 15, 0.05, 5, 42
BATCH = int(os.environ.get("BATCH", 64))
LR = {"convnext_tiny": 1e-4, "vit_small_patch16_224": 1e-4}
DEFAULT_LR = 3e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_frac = float(os.environ.get("MEM_FRAC", 0))
if _frac > 0 and DEVICE.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(_frac)
AMP_DTYPE = torch.bfloat16
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def done_runs(log_file):
    return {json.loads(l)["run_id"] for l in open(log_file)} if Path(log_file).exists() else set()


def record(log_file, rec):
    with open(log_file, "a") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------- data -----

def list_dataset(root: Path):
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    paths, labels = [], []
    for i, c in enumerate(classes):
        for f in sorted(os.listdir(root / c)):
            if f.lower().endswith(IMG_EXTS):
                paths.append(str(root / c / f))
                labels.append(i)
    return paths, np.array(labels), classes


def dedup_exact(paths, labels):
    """Drop exact (MD5-identical) duplicate images, keeping the first occurrence.
    Prevents the same physical image from landing in both a train and a test fold."""
    seen, keep = set(), []
    n_dup = 0
    for i, p in enumerate(paths):
        h = hashlib.md5(open(p, "rb").read()).hexdigest()
        if h in seen:
            n_dup += 1
            continue
        seen.add(h)
        keep.append(i)
    keep = np.array(keep)
    return [paths[i] for i in keep], labels[keep], n_dup


def load_rgb(path, size=IMG_SIZE):
    im = Image.open(path)
    im.draft("RGB", (size * 2, size * 2))
    return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def cache_images(paths, desc):
    out = np.empty((len(paths), IMG_SIZE, IMG_SIZE, 3), np.uint8)
    t0 = time.time()
    for i, p in enumerate(paths):
        out[i] = load_rgb(p)
        if (i + 1) % 3000 == 0:
            log(f"  {desc}: {i + 1}/{len(paths)}")
    log(f"  {desc}: {len(paths)} images in {time.time() - t0:.0f}s")
    return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()


def make_folds(labels, n_folds=N_FOLDS, seed=SPLIT_SEED):
    """Returns an array the length of labels giving each sample's test-fold index."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = np.full(len(labels), -1, dtype=int)
    for k, (_, test_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        fold_of[test_idx] = k
    return fold_of


def train_val_from_pool(labels, pool_idx, val_frac=0.15 / 0.85, seed=42):
    """Stratified train/val split within the non-test pool for one fold."""
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    pool_labels = labels[pool_idx]
    for lab in np.unique(pool_labels):
        idx = pool_idx[pool_labels == lab]
        perm = rng.permutation(idx)
        n_val = max(1, int(round(len(perm) * val_frac)))
        val_idx.extend(perm[:n_val]); train_idx.extend(perm[n_val:])
    return np.array(sorted(train_idx)), np.array(sorted(val_idx))


# ------------------------------------------------------------ model(s) -----

class SEBlock(nn.Module):
    """Squeeze-and-Excitation: global-average-pool -> 2-layer bottleneck -> sigmoid gate."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c = x.shape[:2]
        s = self.fc(x.mean(dim=(2, 3))).view(b, c, 1, 1)
        return x * s


class ResNet50SE(nn.Module):
    """ResNet50 backbone with an optional SE block before global average pooling."""

    def __init__(self, n_classes, pretrained=True, use_se=True, freeze_backbone=False):
        super().__init__()
        self.backbone = timm.create_model("resnet50", pretrained=pretrained, num_classes=0, global_pool="")
        ch = self.backbone.num_features
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(ch, reduction=16)
        self.fc = nn.Linear(ch, n_classes)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x):
        f = self.backbone.forward_features(x)
        if self.use_se:
            f = self.se(f)
        return self.fc(f.mean(dim=(2, 3)))


def build_model(variant, n_classes, pretrained=True):
    if variant == "resnet50_base":
        return ResNet50SE(n_classes, pretrained=pretrained, use_se=False)
    if variant == "resnet50_se":
        return ResNet50SE(n_classes, pretrained=pretrained, use_se=True)
    if variant == "resnet50_nopre":
        return ResNet50SE(n_classes, pretrained=False, use_se=False)
    if variant == "resnet50_frozen":
        return ResNet50SE(n_classes, pretrained=pretrained, use_se=False, freeze_backbone=True)
    return timm.create_model(variant, pretrained=pretrained, num_classes=n_classes)


# ----------------------------------------------------------- aug + loop ----

AUG = {
    "none": dict(hflip=False, vflip=False, rot=0, color=0.0, crop=None),
    "flip": dict(hflip=True, vflip=False, rot=0, color=0.0, crop=None),
    "flip_rot": dict(hflip=True, vflip=False, rot=15, color=0.0, crop=None),
    "default": dict(hflip=True, vflip=False, rot=15, color=0.2, crop=None),
    "strong": dict(hflip=True, vflip=True, rot=30, color=0.3, crop=(0.6, 1.0)),
}


def gpu_aug(x, g, cfg):
    if cfg["hflip"]:
        flip = torch.rand(x.shape[0], generator=g, device=x.device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    if cfg["vflip"]:
        vflip = torch.rand(x.shape[0], generator=g, device=x.device) < 0.5
        x = torch.where(vflip.view(-1, 1, 1, 1), x.flip(-2), x)
    if cfg["rot"] > 0 or cfg["crop"]:
        ang = (torch.rand(x.shape[0], generator=g, device=x.device) * 2 - 1) * cfg["rot"]
        if cfg["crop"]:
            lo, hi = cfg["crop"]
            scale = lo + torch.rand(x.shape[0], generator=g, device=x.device) * (hi - lo)
        else:
            scale = torch.ones(x.shape[0], device=x.device)
        rad = ang * math.pi / 180
        c, s = torch.cos(rad) / scale, torch.sin(rad) / scale
        theta = torch.zeros(x.shape[0], 2, 3, device=x.device)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c, -s, s, c
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    if cfg["color"] > 0:
        cj = cfg["color"]
        b = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * cj
        x = (x * b).clamp(0, 1)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        ct = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * cj
        x = ((x - m) * ct + m).clamp(0, 1)
        gray = x.mean(1, keepdim=True)
        sat = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * cj
        x = ((x - gray) * sat + gray).clamp(0, 1)
    return x


def prep(xb, train, g=None, aug="default", size=IMG_SIZE):
    x = xb.to(DEVICE, non_blocking=True).float().div_(255)
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    if train:
        x = gpu_aug(x, g, AUG[aug])
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model, X, bs=128, size=IMG_SIZE):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
            logit = model(prep(X[i:i + bs], False, size=size)).float()
        out.append(logit.argmax(1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_proba(model, X, bs=128, size=IMG_SIZE):
    """Returns (pred, confidence) where confidence is the softmax probability
    of the predicted class, used for Expected Calibration Error / Brier score."""
    model.eval()
    preds, confs = [], []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
            logit = model(prep(X[i:i + bs], False, size=size)).float()
        prob = torch.softmax(logit, dim=1)
        conf, pred = prob.max(dim=1)
        preds.append(pred.cpu()); confs.append(conf.cpu())
    return torch.cat(preds).numpy(), torch.cat(confs).numpy()


def count_params(net):
    return sum(p.numel() for p in net.parameters())


@torch.no_grad()
def measure_latency(net, size=IMG_SIZE, n_warmup=10, n_iter=50, bs=1):
    net.eval()
    x = torch.rand(bs, 3, size, size, device=DEVICE).contiguous(memory_format=torch.channels_last)
    for _ in range(n_warmup):
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
            net(x)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_iter):
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
            net(x)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / n_iter * 1000  # ms/image at batch size `bs`


def scores(y, pred, labels):
    return dict(acc=float((y == pred).mean()),
                f1=float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
                prec=float(precision_score(y, pred, average="macro", labels=labels, zero_division=0)),
                rec=float(recall_score(y, pred, average="macro", labels=labels, zero_division=0)))


def train(variant, n_classes, Xtr, ytr, Xva, yva, seed,
          class_weighted=False, aug="default", img_size=IMG_SIZE,
          label_smoothing=0.0, epochs=EPOCHS):
    set_seed(seed)
    net = build_model(variant, n_classes).to(DEVICE).to(memory_format=torch.channels_last)
    lr = LR.get(variant, DEFAULT_LR)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=WD)
    bs = min(BATCH, len(ytr))
    steps = max(1, len(ytr) // bs)
    total, warm = steps * epochs, steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    weight = None
    if class_weighted:
        counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
        counts[counts == 0] = 1
        w = 1.0 / counts
        w = w / w.mean()
        weight = torch.tensor(w, dtype=torch.float32, device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    gcpu = torch.Generator().manual_seed(seed)
    best_f1, best_state, best_ep, hist = -1.0, None, 0, []
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(ytr), generator=gcpu).numpy()
        tot = 0.0
        for s in range(steps):
            idx = perm[s * bs:(s + 1) * bs]
            xb = prep(Xtr[idx], True, g, aug=aug, size=img_size)
            yb = torch.from_numpy(ytr[idx]).to(DEVICE)
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
                loss = crit(net(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step(); sched.step()
            tot += loss.detach().item()
        pv = predict(net, Xva, size=img_size)
        f1 = f1_score(yva, pv, average="macro", zero_division=0)
        hist.append(dict(epoch=ep, train_loss=tot / steps, val_f1=float(f1)))
        if f1 > best_f1:
            best_f1, best_ep = float(f1), ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, dict(best_epoch=best_ep, best_val_f1=best_f1, hist=hist)
