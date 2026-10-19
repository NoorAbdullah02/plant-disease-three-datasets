"""Shared utilities: data loading, the fixed PlantVillage split, training and evaluation.

Every experiment script in this folder imports from here, so the protocol is defined once:
224x224 input, AdamW (weight decay 0.05), batch 64, learning rate 3e-4 (1e-4 for ConvNeXt-T
and ViT-S/16), one warm-up epoch then cosine decay, 15 epochs, bfloat16, and the epoch with
the best validation macro-F1.

Set DATA_ROOT below (or the PLANT_DATA_ROOT environment variable) to the folder that holds
the datasets. Expected layout:

    DATA_ROOT/
      archive(1)/plantvillage dataset/color/      PlantVillage, 38 class folders
      archive(1)/plantvillage dataset/segmented/  the same leaves without background
      plant-pathology-2020-fgvc7/                 train.csv and images/
      bracol/coffee-datasets/coffee-datasets/leaf/  dataset.csv and images/
"""
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score

REPO = Path(__file__).resolve().parent.parent          # the repository root
LOGS = REPO / "logs"                                   # one JSON line per run
LOGS.mkdir(exist_ok=True)

DATA_ROOT = Path(os.environ.get("PLANT_DATA_ROOT", "/Research/Plant"))
PV_COLOR = DATA_ROOT / "archive(1)" / "plantvillage dataset" / "color"
PV_SEG = DATA_ROOT / "archive(1)" / "plantvillage dataset" / "segmented"
PP2020_DIR = DATA_ROOT / "plant-pathology-2020-fgvc7"
BRACOL_DIR = DATA_ROOT / "bracol" / "coffee-datasets" / "coffee-datasets" / "leaf"

# ---- protocol ----
IMG_SIZE, EPOCHS, WD = 224, 15, 0.05
BATCH = int(os.environ.get("BATCH", 64))               # lowered automatically on out-of-memory
LR = {"convnext_tiny": 1e-4, "vit_small_patch16_224": 1e-4}
DEFAULT_LR = 3e-4
SPLIT_SEED, TEST_FRAC, VAL_FRAC, PV_FRAC = 42, 0.2, 0.15, 0.20
MODELS = os.environ.get("MODELS", "resnet18,convnext_tiny").split(",")
SEEDS = [0, 1, 2]
FRACTIONS = [0.10, 0.25, 0.50, 1.00]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_frac = float(os.environ.get("MEM_FRAC", 0))           # cap our share of a shared GPU
if _frac > 0 and DEVICE.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(_frac)
AMP_DTYPE = torch.bfloat16
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def done_runs(log_file):
    """Run ids already recorded, so a script can be stopped and restarted."""
    return {json.loads(l)["run_id"] for l in open(log_file)} if Path(log_file).exists() else set()


def record(log_file, rec):
    with open(log_file, "a") as f:
        f.write(json.dumps(rec) + "\n")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_rgb(path, size=IMG_SIZE):
    im = Image.open(path)
    im.draft("RGB", (size * 2, size * 2))
    return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def cache(paths, desc):
    out = np.empty((len(paths), IMG_SIZE, IMG_SIZE, 3), np.uint8)
    t0 = time.time()
    for i, p in enumerate(paths):
        out[i] = load_rgb(p)
        if (i + 1) % 2000 == 0:
            log(f"  {desc}: {i + 1}/{len(paths)}")
    log(f"  {desc}: {len(paths)} images in {time.time() - t0:.0f}s")
    return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()


def pv_dataframe():
    classes = sorted(d.name for d in PV_COLOR.iterdir() if d.is_dir() and "___" in d.name)
    rows = []
    for i, c in enumerate(classes):
        for f in sorted(os.listdir(PV_COLOR / c)):
            if f.lower().endswith(IMG_EXTS):
                stem = re.sub(r"_final_masked$", "", os.path.splitext(f)[0].lower())
                rows.append((str(PV_COLOR / c / f), i, f"{c}/{stem}"))
    df = pd.DataFrame(rows, columns=["path", "label", "key"]).drop_duplicates("key")
    return df.sort_values("key").reset_index(drop=True), classes


def pv_split(df):
    """Reproduces the split of the main experiments (seed 42, nested subsets)."""
    rng = np.random.RandomState(SPLIT_SEED)
    labels = df["label"].values
    test_mask = np.zeros(len(df), bool)
    pool_rank = np.full(len(df), -1, np.int64)
    class_n = {}
    for lab in sorted(np.unique(labels)):
        idx = np.where(labels == lab)[0]
        perm = rng.permutation(idx)
        n_test = int(round(len(perm) * TEST_FRAC))
        test_mask[perm[:n_test]] = True
        pool_rank[perm[n_test:]] = np.arange(len(perm) - n_test)
        class_n[lab] = len(perm)
    tr, va = [], []
    for lab, n in class_n.items():
        idx = np.where((labels == lab) & (~test_mask))[0]
        idx = idx[np.argsort(pool_rank[idx])]
        m = min(len(idx), max(2, int(round(PV_FRAC * n))))
        k = max(1, int(round(VAL_FRAC * m)))
        tr.extend(idx[: m - k]); va.extend(idx[m - k: m])      # val is part of the m selected images
    return np.where(test_mask)[0], np.array(sorted(tr)), np.array(sorted(va))


def gpu_aug(x, g):
    flip = torch.rand(x.shape[0], generator=g, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    ang = (torch.rand(x.shape[0], generator=g, device=x.device) * 2 - 1) * 15.0
    theta = torch.zeros(x.shape[0], 2, 3, device=x.device)
    c, s = torch.cos(ang * math.pi / 180), torch.sin(ang * math.pi / 180)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c, -s, s, c
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    b = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * 0.2
    x = (x * b).clamp(0, 1)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    ct = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * 0.2
    x = ((x - m) * ct + m).clamp(0, 1)
    gray = x.mean(1, keepdim=True)
    sat = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * 0.2
    return ((x - gray) * sat + gray).clamp(0, 1)


def prep(xb, train, g=None):
    x = xb.to(DEVICE, non_blocking=True).float().div_(255)
    if train:
        x = gpu_aug(x, g)
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model, X, allowed=None, bs=128):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
            logit = model(prep(X[i:i + bs], False)).float()
        if allowed is not None:
            mask = torch.full((logit.shape[1],), -1e4, device=logit.device)
            mask[allowed] = 0
            logit = logit + mask
        out.append(logit.argmax(1).cpu())
    return torch.cat(out).numpy()


def scores(y, pred, labels):
    return dict(acc=float((y == pred).mean()),
                f1=float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
                prec=float(precision_score(y, pred, average="macro", labels=labels, zero_division=0)),
                rec=float(recall_score(y, pred, average="macro", labels=labels, zero_division=0)))


def train(model_name, n_classes, Xtr, ytr, Xva, yva, seed, init_state=None, val_labels=None):
    set_seed(seed)
    net = timm.create_model(model_name, pretrained=init_state is None, num_classes=n_classes)
    if init_state is not None:
        own = net.state_dict()
        keep = {k: v for k, v in init_state.items() if k in own and own[k].shape == v.shape}
        missing = [k for k in own if k not in keep]
        net.load_state_dict(keep, strict=False)          # a different head (e.g. 5 classes) stays random
        if missing:
            print(f"    (re-initialised {len(missing)} tensors: {missing[:2]} ...)", flush=True)
    net = net.to(DEVICE).to(memory_format=torch.channels_last)
    lr = LR.get(model_name, DEFAULT_LR)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=WD)
    bs = min(BATCH, len(ytr))
    steps = max(1, len(ytr) // bs)
    total, warm = steps * EPOCHS, steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    crit = nn.CrossEntropyLoss()
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    gcpu = torch.Generator().manual_seed(seed)
    best_f1, best_state, best_ep, hist = -1.0, None, 0, []
    for ep in range(1, EPOCHS + 1):
        net.train()
        perm = torch.randperm(len(ytr), generator=gcpu).numpy()
        tot = 0.0
        for s in range(steps):
            idx = perm[s * bs:(s + 1) * bs]
            xb, yb = prep(Xtr[idx], True, g), torch.from_numpy(ytr[idx]).to(DEVICE)
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
                loss = crit(net(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step(); sched.step()
            tot += loss.detach().item()
        pv = predict(net, Xva)
        f1 = f1_score(yva, pv, average="macro", labels=val_labels, zero_division=0)
        hist.append(dict(epoch=ep, train_loss=tot / steps, val_f1=float(f1)))
        if f1 > best_f1:
            best_f1, best_ep = float(f1), ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, dict(best_epoch=best_ep, best_val_f1=best_f1, hist=hist)


# ---- helpers for the joint model (288 px, strong augmentation) ----

def strong_aug(x, g):
    flip = torch.rand(x.shape[0], generator=g, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    vflip = torch.rand(x.shape[0], generator=g, device=x.device) < 0.2
    x = torch.where(vflip.view(-1, 1, 1, 1), x.flip(-2), x)
    ang = (torch.rand(x.shape[0], generator=g, device=x.device) * 2 - 1) * 25.0
    scale = 1 + (torch.rand(x.shape[0], generator=g, device=x.device) * 2 - 1) * 0.15
    rad = ang * np.pi / 180
    c, s = torch.cos(rad) / scale, torch.sin(rad) / scale
    theta = torch.zeros(x.shape[0], 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c, -s, s, c
    theta[:, :, 2] = (torch.rand(x.shape[0], 2, generator=g, device=x.device) * 2 - 1) * 0.1
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), mode="bilinear",
                      padding_mode="reflection", align_corners=False)
    b = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * 0.3
    x = (x * b).clamp(0, 1)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    ct = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * 0.3
    x = ((x - m) * ct + m).clamp(0, 1)
    gray = x.mean(1, keepdim=True)
    sat = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * 0.3
    return ((x - gray) * sat + gray).clamp(0, 1)


def put(x, train, g=None):
    x = x.to(DEVICE, non_blocking=True).float().div_(255)
    if train:
        x = strong_aug(x, g)
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def logits(net, X, bs=48, tta=True):
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = put(X[i:i + bs], False)
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
            l = net(xb).float()
            if tta:
                l = l + net(xb.flip(-1)).float()
        out.append(l.cpu())
    return torch.cat(out)


def masked_pred(l, allowed=None):
    if allowed is not None:
        m = torch.full((l.shape[1],), -1e4)
        m[allowed] = 0
        l = l + m
    return l.argmax(1).numpy()
