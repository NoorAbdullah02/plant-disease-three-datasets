"""Experiment E: how much field data closes the lab-to-field gap?

Three settings, all tested on the official PlantDoc test split (252 images):

  E1  PlantVillage only, PlantDoc never seen          (zero-shot baseline)
  E2  ImageNet -> PlantDoc train                      (field data only)
  E3  ImageNet -> PlantVillage -> PlantDoc train      (lab pre-training + field data)

E2/E3 are repeated with 10, 25, 50 and 100 % of the PlantDoc training split,
two architectures and three seeds. Training protocol is identical to the main
experiments (see results/experiment_setup.json).

Results are appended to results_field/runs_field.jsonl (runs already present are
skipped, so the script can be stopped and restarted).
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
from torchvision.transforms import v2

ROOT = Path("/Research/Plant")
PV_COLOR = ROOT / "archive(1)" / "plantvillage dataset" / "color"
PLANTDOC_TRAIN, PLANTDOC_TEST = ROOT / "archive" / "train", ROOT / "archive" / "test"
OUT = ROOT / "results_field"
(OUT / "csv").mkdir(parents=True, exist_ok=True)
LOG = OUT / "runs_field.jsonl"

# ---- protocol (same as the main experiments) ----
IMG_SIZE, EPOCHS, WD = 224, 15, 0.05
BATCH = int(os.environ.get("FIELD_BATCH", 64))          # lowered automatically by the supervisor on OOM
LR = {"convnext_tiny": 1e-4, "vit_small_patch16_224": 1e-4}
DEFAULT_LR = 3e-4
SPLIT_SEED, TEST_FRAC, VAL_FRAC, PV_FRAC = 42, 0.2, 0.15, 0.20
MODELS = os.environ.get("FIELD_MODELS", "resnet18,convnext_tiny").split(",")   # supervisor may restrict this
SEEDS = [0, 1, 2]
FRACTIONS = [0.10, 0.25, 0.50, 1.00]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_frac = float(os.environ.get("FIELD_MEM_FRAC", 0))      # cap our share of the GPU so other jobs keep theirs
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


# ---------------------------------------------------------------- data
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


def map_to_pv(folder):
    t = set(re.sub(r"[^a-z0-9]+", " ", folder.lower()).split())
    fix = {"soyabean": "soybean", "mould": "mold", "grey": "gray", "leafs": "leaf"}
    t = {fix.get(w, w) for w in t}
    base = {"leaf", "leaves", "healthy", "bell", "sour", "including", "maize"}
    only = lambda *crop: t <= (base | set(crop))
    if "apple" in t:
        if "scab" in t: return "Apple___Apple_scab"
        if "rust" in t: return "Apple___Cedar_apple_rust"
        if "rot" in t: return "Apple___Black_rot"
        return "Apple___healthy" if only("apple") else None
    if "blueberry" in t: return "Blueberry___healthy" if only("blueberry") else None
    if "cherry" in t:
        if "powdery" in t: return "Cherry_(including_sour)___Powdery_mildew"
        return "Cherry_(including_sour)___healthy" if only("cherry") else None
    if "corn" in t or "maize" in t:
        if "gray" in t or "cercospora" in t: return "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"
        if "blight" in t: return "Corn_(maize)___Northern_Leaf_Blight"
        if "rust" in t: return "Corn_(maize)___Common_rust_"
        return "Corn_(maize)___healthy" if only("corn", "maize") else None
    if "grape" in t:
        if "black" in t and "rot" in t: return "Grape___Black_rot"
        if "esca" in t or "measles" in t: return "Grape___Esca_(Black_Measles)"
        if "blight" in t or "isariopsis" in t: return "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"
        return "Grape___healthy" if only("grape") else None
    if "peach" in t:
        if "bacterial" in t or "spot" in t: return "Peach___Bacterial_spot"
        return "Peach___healthy" if only("peach") else None
    if "pepper" in t:
        if "bacterial" in t or "spot" in t: return "Pepper,_bell___Bacterial_spot"
        return "Pepper,_bell___healthy" if only("pepper") else None
    if "potato" in t:
        if "early" in t: return "Potato___Early_blight"
        if "late" in t: return "Potato___Late_blight"
        return "Potato___healthy" if only("potato") else None
    if "raspberry" in t: return "Raspberry___healthy" if only("raspberry") else None
    if "soybean" in t: return "Soybean___healthy" if only("soybean") else None
    if "squash" in t: return "Squash___Powdery_mildew" if "powdery" in t else None
    if "strawberry" in t:
        if "scorch" in t: return "Strawberry___Leaf_scorch"
        return "Strawberry___healthy" if only("strawberry") else None
    if "tomato" in t:
        if "septoria" in t: return "Tomato___Septoria_leaf_spot"
        if {"spider", "mites", "mite"} & t: return "Tomato___Spider_mites Two-spotted_spider_mite"
        if "target" in t: return "Tomato___Target_Spot"
        if "mosaic" in t: return "Tomato___Tomato_mosaic_virus"
        if "yellow" in t or "curl" in t: return "Tomato___Tomato_Yellow_Leaf_Curl_Virus"
        if "mold" in t: return "Tomato___Leaf_Mold"
        if "bacterial" in t: return "Tomato___Bacterial_spot"
        if "early" in t: return "Tomato___Early_blight"
        if "late" in t: return "Tomato___Late_blight"
        return "Tomato___healthy" if only("tomato") else None
    return None


def plantdoc_frame(root, classes):
    rows = []
    for folder in sorted(os.listdir(root)):
        tgt = map_to_pv(folder)
        if tgt is None or tgt not in classes:
            continue
        for f in sorted(os.listdir(root / folder)):
            if f.lower().endswith(IMG_EXTS):
                rows.append((str(root / folder / f), classes.index(tgt), folder))
    return pd.DataFrame(rows, columns=["path", "label", "folder"])


def ahash(path, s=16):
    im = Image.open(path); im.draft("L", (s * 4, s * 4))
    a = np.asarray(im.convert("L").resize((s, s), Image.BILINEAR), dtype=np.float32)
    return (a > a.mean()).flatten()


def duplicate_mask(train_paths, test_paths, max_hamming=10):
    """True for test images that are (near-)duplicates of a training image.
    PlantDoc contains a few images that appear in both splits, sometimes with different labels."""
    Htr = np.array([ahash(p) for p in train_paths])
    Hte = np.array([ahash(p) for p in test_paths])
    dist = (Hte[:, None, :] != Htr[None, :, :]).sum(2)
    return dist.min(1) <= max_hamming


# ---------------------------------------------------------------- training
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


def both_scores(y, pred, labels, keep, clean_labels):
    out = {f"pd_{k}": v for k, v in scores(y, pred, labels).items()}
    out.update({f"pdclean_{k}": v for k, v in scores(y[keep], pred[keep], clean_labels).items()})
    return out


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


# ---------------------------------------------------------------- main
def done_runs():
    if not LOG.exists():
        return set()
    return {json.loads(l)["run_id"] for l in open(LOG)}


def record(d):
    with open(LOG, "a") as f:
        f.write(json.dumps(d) + "\n")
    log("  saved", d["run_id"], {k: round(v, 4) for k, v in d.items() if k.startswith("pd_")})


def main():
    log("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "", "| batch", BATCH, "| mem cap", _frac or "none")
    df_pv, classes = pv_dataframe()
    test_idx, tr_idx, va_idx = pv_split(df_pv)
    log(f"PlantVillage: {len(df_pv)} images | train {len(tr_idx)} val {len(va_idx)} test {len(test_idx)}")

    pd_tr = plantdoc_frame(PLANTDOC_TRAIN, classes)
    pd_te = plantdoc_frame(PLANTDOC_TEST, classes)
    test_labels = sorted(pd_te.label.unique())
    dup = duplicate_mask(pd_tr.path.values, pd_te.path.values)
    keep = ~dup
    clean_labels = sorted(np.unique(pd_te.label.values[keep]))
    log(f"PlantDoc test images that duplicate a training image: {int(dup.sum())} / {len(pd_te)}")
    allowed = sorted(set(pd_tr.label) | set(pd_te.label))
    log(f"PlantDoc: train {len(pd_tr)} ({pd_tr.label.nunique()} classes), test {len(pd_te)} ({len(test_labels)} classes)")

    log("caching images ...")
    Xpv_tr = cache(df_pv.path.values[tr_idx], "PV train")
    Xpv_va = cache(df_pv.path.values[va_idx], "PV val")
    Xpv_te = cache(df_pv.path.values[test_idx], "PV test")
    Xpd_tr = cache(pd_tr.path.values, "PlantDoc train")
    Xpd_te = cache(pd_te.path.values, "PlantDoc test")
    ypv_tr, ypv_va, ypv_te = (df_pv.label.values[i] for i in (tr_idx, va_idx, test_idx))
    ypd_tr, ypd_te = pd_tr.label.values, pd_te.label.values

    # nested stratified subsets of the PlantDoc training split, with a 15 % validation part
    rng = np.random.RandomState(SPLIT_SEED)
    order = {}
    for lab in np.unique(ypd_tr):
        idx = np.where(ypd_tr == lab)[0]
        order[lab] = rng.permutation(idx)

    def pd_subset(frac):
        tr, va = [], []
        for lab, idx in order.items():
            m = max(2, int(round(frac * len(idx))))
            k = max(1, int(round(VAL_FRAC * m)))
            tr.extend(idx[: m - k]); va.extend(idx[m - k: m])
        return np.array(sorted(tr)), np.array(sorted(va))

    have = done_runs()
    base_states = {}
    for model_name in MODELS:
        for seed in SEEDS:
            ck = OUT / f"base_{model_name}_s{seed}.pt"
            rid = f"E1_{model_name}_s{seed}"
            if ck.exists():
                base_states[(model_name, seed)] = torch.load(ck, map_location="cpu")
                if rid in have:
                    continue
            t0 = time.time()
            if not ck.exists():
                log(f"training PlantVillage base model {model_name} seed {seed}")
                net, info = train(model_name, len(classes), Xpv_tr, ypv_tr, Xpv_va, ypv_va, seed)
                state = {k: v.cpu() for k, v in net.state_dict().items()}
                torch.save(state, ck)
                base_states[(model_name, seed)] = state
            else:
                net = timm.create_model(model_name, pretrained=False, num_classes=len(classes))
                net.load_state_dict(base_states[(model_name, seed)]); net = net.to(DEVICE).to(memory_format=torch.channels_last)
                info = dict(best_epoch=None, best_val_f1=None, hist=[])
            pv_s = scores(ypv_te, predict(net, Xpv_te), list(range(len(classes))))
            pd_s = both_scores(ypd_te, predict(net, Xpd_te, allowed), test_labels, keep, clean_labels)
            record(dict(run_id=rid, setting="E1_zeroshot", model=model_name, seed=seed, frac=0.0,
                        n_field_train=0, n_test_clean=int(keep.sum()), batch=BATCH, minutes=(time.time() - t0) / 60,
                        **pd_s, **{f"pv_{k}": v for k, v in pv_s.items()},
                        best_epoch=info["best_epoch"], hist=info["hist"]))
            del net; torch.cuda.empty_cache()

    for setting in ["E2_field_only", "E3_pv_then_field"]:
        for model_name in MODELS:
            for frac in FRACTIONS:
                for seed in SEEDS:
                    rid = f"{setting}_{model_name}_f{frac:.2f}_s{seed}"
                    if rid in have:
                        continue
                    tr_i, va_i = pd_subset(frac)
                    init = base_states[(model_name, seed)] if setting.startswith("E3") else None
                    log(f"{rid}: {len(tr_i)} train / {len(va_i)} val field images")
                    t0 = time.time()
                    net, info = train(model_name, len(classes), Xpd_tr[tr_i], ypd_tr[tr_i], Xpd_tr[va_i], ypd_tr[va_i],
                                      seed, init_state=init, val_labels=sorted(np.unique(ypd_tr[va_i])))
                    pd_s = both_scores(ypd_te, predict(net, Xpd_te, allowed), test_labels, keep, clean_labels)
                    pv_s = scores(ypv_te, predict(net, Xpv_te), list(range(len(classes))))
                    record(dict(run_id=rid, setting=setting, model=model_name, seed=seed, frac=frac,
                                n_field_train=int(len(tr_i)), n_test_clean=int(keep.sum()), batch=BATCH, minutes=(time.time() - t0) / 60,
                                **pd_s, **{f"pv_{k}": v for k, v in pv_s.items()},
                                best_epoch=info["best_epoch"], hist=info["hist"]))
                    del net; torch.cuda.empty_cache()

    # ---- summary table ----
    R = pd.DataFrame([json.loads(l) for l in open(LOG)])
    g = R.groupby(["setting", "model", "frac"])[["pd_f1", "pd_acc", "pdclean_f1", "pv_f1"]].agg(["mean", "std"]).round(4)
    g.to_csv(OUT / "csv" / "field_finetune.csv")
    print(g.to_string())
    log("done ->", OUT)


if __name__ == "__main__":
    main()
