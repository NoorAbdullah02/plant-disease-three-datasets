"""Extended ablation: the same ten settings on ConvNeXt-T, plus a longer schedule for A0/A1.

The main study ran the ablation on ResNet-18 only (part B). Two questions follow from it:
  * are the conclusions architecture-specific?            -> repeat all ten settings on ConvNeXt-T
  * how much of the A1 gap is just the 15-epoch budget?   -> rerun A0 and A1 with 30 epochs

Protocol, data splits and metrics are identical to the main study
(results/experiment_setup.json). Results -> results_field/runs_ablation_ext.jsonl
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
from sklearn.metrics import f1_score, precision_score, recall_score

import experiment_field_finetune as base
from experiment_field_finetune import (DEVICE, cache, log, plantdoc_frame, pv_dataframe, pv_split, scores, set_seed)
from experiment_field_pp2020 import pp_frame

ROOT = Path("/Research/Plant")
PV_COLOR = ROOT / "archive(1)" / "plantvillage dataset" / "color"
PV_SEG = ROOT / "archive(1)" / "plantvillage dataset" / "segmented"
PLANTDOC = [ROOT / "archive" / "train", ROOT / "archive" / "test"]
OUT = ROOT / "results_field"
LOG = OUT / "runs_ablation_ext.jsonl"

IMG_SIZE, WD, DEFAULT_LR = 224, 0.05, 3e-4
LR = {"convnext_tiny": 1e-4}
BATCH = int(os.environ.get("ABL_BATCH", 64))
SEEDS = [0, 1, 2]
AMP = torch.bfloat16
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

AUG = {  # same presets as the main study
    "none":     dict(hflip=False, vflip=False, rot=0,  color=0.0, rrc=None),
    "flip":     dict(hflip=True,  vflip=False, rot=0,  color=0.0, rrc=None),
    "flip_rot": dict(hflip=True,  vflip=False, rot=15, color=0.0, rrc=None),
    "default":  dict(hflip=True,  vflip=False, rot=15, color=0.2, rrc=None),
    "strong":   dict(hflip=True,  vflip=True,  rot=30, color=0.3, rrc=(0.6, 1.0)),
}
ABLATIONS = [
    ("A0", "Baseline (full setting)", {}),
    ("A1", "No ImageNet pre-training", dict(pretrained=False)),
    ("A2", "Frozen backbone (linear probe)", dict(freeze=True, lr=1e-3)),
    ("A3", "No data augmentation", dict(aug="none")),
    ("A4", "Horizontal flip only", dict(aug="flip")),
    ("A5", "Flip + rotation (no color jitter)", dict(aug="flip_rot")),
    ("A6", "Strong augmentation", dict(aug="strong")),
    ("A7", "Segmented (background-removed) input", dict(variant="segmented")),
    ("A8", "Input resolution 128 px", dict(img_size=128)),
    ("A9", "Label smoothing 0.1", dict(label_smoothing=0.1)),
]
# (model, list of ablations, epochs, tag)
JOBS = [
    ("convnext_tiny", ABLATIONS, 15, "convnext"),
    ("resnet18", [a for a in ABLATIONS if a[0] in ("A0", "A1")], 30, "long"),
]


def gpu_aug(x, g, p):
    if p["hflip"]:
        m = torch.rand(x.shape[0], generator=g, device=x.device) < 0.5
        x = torch.where(m.view(-1, 1, 1, 1), x.flip(-1), x)
    if p["vflip"]:
        m = torch.rand(x.shape[0], generator=g, device=x.device) < 0.5
        x = torch.where(m.view(-1, 1, 1, 1), x.flip(-2), x)
    if p["rot"] or p["rrc"]:
        n = x.shape[0]
        ang = (torch.rand(n, generator=g, device=x.device) * 2 - 1) * p["rot"]
        rad = ang * math.pi / 180
        scale = torch.ones(n, device=x.device)
        if p["rrc"]:
            lo, hi = p["rrc"]
            scale = torch.sqrt(lo + (hi - lo) * torch.rand(n, generator=g, device=x.device))
        c, s = torch.cos(rad) / scale, torch.sin(rad) / scale
        theta = torch.zeros(n, 2, 3, device=x.device)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c, -s, s, c
        if p["rrc"]:
            theta[:, :, 2] = (torch.rand(n, 2, generator=g, device=x.device) * 2 - 1) * (1 - scale.view(-1, 1))
        x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), mode="bilinear",
                          padding_mode="reflection", align_corners=False)
    if p["color"]:
        c = p["color"]
        b = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * c
        x = (x * b).clamp(0, 1)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        ct = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * c
        x = ((x - m) * ct + m).clamp(0, 1)
        gray = x.mean(1, keepdim=True)
        sat = 1 + (torch.rand(x.shape[0], 1, 1, 1, generator=g, device=x.device) * 2 - 1) * c
        x = ((x - gray) * sat + gray).clamp(0, 1)
    return x


def prep(xb, img_size, train=False, g=None, aug=None):
    x = xb.to(DEVICE, non_blocking=True).float().div_(255)
    if x.shape[-1] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False, antialias=True)
    if train and aug is not None:
        x = gpu_aug(x, g, AUG[aug])
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(net, X, img_size, allowed=None, bs=96):
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=AMP, enabled=DEVICE.type == "cuda"):
            l = net(prep(X[i:i + bs], img_size)).float()
        if allowed is not None:
            m = torch.full((l.shape[1],), -1e4, device=l.device)
            m[allowed] = 0
            l = l + m
        out.append(l.argmax(1).cpu())
    return torch.cat(out).numpy()


def pv_key(cls, fname):
    stem = re.sub(r"_final_masked$", "", os.path.splitext(fname)[0].lower())
    return f"{cls}/{stem}"


def segmented_paths(df_color, classes):
    """Matches every color image to its segmented version (uuid prefix may differ)."""
    rows = []
    for c in classes:
        d = PV_SEG / c
        if not d.is_dir():
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append((pv_key(c, f), str(d / f)))
    seg = dict(rows)
    uu = re.compile(r"/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}___")
    loose = lambda k: uu.sub("/", k)
    from collections import Counter
    n_seg, n_col = Counter(loose(k) for k, _ in rows), Counter(df_color.key.map(loose))
    loose_map = {loose(k): p for k, p in rows if n_seg[loose(k)] == 1 and n_col[loose(k)] == 1}
    return [seg.get(k) or loose_map.get(loose(k)) for k in df_color.key]


def train_one(model_name, cfg, n_classes, data, seed, epochs):
    Xtr, ytr, Xva, yva = data
    set_seed(seed)
    img_size = cfg.get("img_size", IMG_SIZE)
    net = timm.create_model(model_name, pretrained=cfg.get("pretrained", True), num_classes=n_classes)
    if cfg.get("freeze"):
        for p in net.parameters():
            p.requires_grad = False
        for p in net.get_classifier().parameters():
            p.requires_grad = True
    net = net.to(DEVICE).to(memory_format=torch.channels_last)
    lr = cfg.get("lr") or LR.get(model_name, DEFAULT_LR)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=WD)
    bs = min(BATCH, len(ytr))
    steps = max(1, len(ytr) // bs)
    total, warm = steps * epochs, steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    gc = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, hist = -1.0, None, 0, []
    for ep in range(1, epochs + 1):
        net.eval() if cfg.get("freeze") else net.train()
        perm = torch.randperm(len(ytr), generator=gc).numpy()
        tot = 0.0
        for s in range(steps):
            idx = perm[s * bs:(s + 1) * bs]
            xb = prep(Xtr[idx], img_size, True, g, cfg.get("aug", "default"))
            yb = torch.from_numpy(ytr[idx]).to(DEVICE)
            with torch.autocast("cuda", dtype=AMP, enabled=DEVICE.type == "cuda"):
                loss = crit(net(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step(); sched.step()
            tot += loss.detach().item()
        f1 = f1_score(yva, predict(net, Xva, img_size), average="macro", zero_division=0)
        hist.append(dict(epoch=ep, train_loss=tot / steps, val_f1=float(f1)))
        if f1 > best:
            best, best_ep = float(f1), ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, dict(best_epoch=best_ep, best_val_f1=best, hist=hist)


def main():
    log(f"extended ablation | batch {BATCH}")
    df, classes = pv_dataframe()
    test_idx, tr_idx, va_idx = pv_split(df)
    seg_paths = segmented_paths(df, classes)
    matched = sum(p is not None for p in seg_paths)
    log(f"PlantVillage {len(df)} images | train {len(tr_idx)} val {len(va_idx)} test {len(test_idx)} "
        f"| segmented matched {matched / len(df) * 100:.2f}%")

    pdoc = pd.concat([plantdoc_frame(r, classes) for r in PLANTDOC], ignore_index=True)
    pp = pp_frame(classes)
    log(f"PlantDoc {len(pdoc)} | Plant Pathology 2020 {len(pp)}")

    log("caching images ...")
    Xc_tr, Xc_va, Xc_te = (cache(df.path.values[i], n) for i, n in
                           [(tr_idx, "PV color train"), (va_idx, "PV color val"), (test_idx, "PV color test")])
    seg = np.array(seg_paths, dtype=object)
    Xs_tr, Xs_va, Xs_te = (cache(seg[i], n) for i, n in
                           [(tr_idx, "PV segm train"), (va_idx, "PV segm val"), (test_idx, "PV segm test")])
    Xpd = cache(pdoc.path.values, "PlantDoc")
    Xpp = cache(pp.path.values, "Plant Path 2020")
    ytr, yva, yte = (df.label.values[i] for i in (tr_idx, va_idx, test_idx))
    ypd, ypp = pdoc.label.values, pp.label.values
    pd_allowed, pp_allowed = sorted(np.unique(ypd)), sorted(np.unique(ypp))
    all_labels = list(range(len(classes)))

    have = {json.loads(l)["run_id"] for l in open(LOG)} if LOG.exists() else set()
    for model_name, abls, epochs, tag in JOBS:
        for aid, name, cfg in abls:
            for seed in SEEDS:
                rid = f"ABLEXT_{tag}_{aid}_s{seed}"
                if rid in have:
                    continue
                img_size = cfg.get("img_size", IMG_SIZE)
                segmented = cfg.get("variant") == "segmented"
                data = ((Xs_tr, ytr, Xs_va, yva) if segmented else (Xc_tr, ytr, Xc_va, yva))
                log(f"{rid}: {model_name}, {name}, {epochs} epochs")
                t0 = time.time()
                net, info = train_one(model_name, cfg, len(classes), data, seed, epochs)
                rec = dict(run_id=rid, tag=tag, model=model_name, ablation=aid, setting=name, seed=seed,
                           epochs=epochs, batch=BATCH, minutes=(time.time() - t0) / 60,
                           best_epoch=info["best_epoch"],
                           pv_color_f1=scores(yte, predict(net, Xc_te, img_size), all_labels)["f1"],
                           pv_segmented_f1=scores(yte, predict(net, Xs_te, img_size), all_labels)["f1"],
                           PlantDoc_f1=scores(ypd, predict(net, Xpd, img_size, pd_allowed), pd_allowed)["f1"],
                           PlantPath2020_f1=scores(ypp, predict(net, Xpp, img_size, pp_allowed), pp_allowed)["f1"],
                           hist=info["hist"])
                with open(LOG, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                log(f"  saved {rid}: PV-color {rec['pv_color_f1']*100:.2f} | PV-segm {rec['pv_segmented_f1']*100:.2f} "
                    f"| PlantDoc {rec['PlantDoc_f1']*100:.2f} | PP2020 {rec['PlantPath2020_f1']*100:.2f}")
                del net; torch.cuda.empty_cache()

    R = pd.DataFrame([json.loads(l) for l in open(LOG)])
    g = R.groupby(["tag", "ablation"])[["pv_color_f1", "pv_segmented_f1", "PlantDoc_f1", "PlantPath2020_f1"]] \
         .agg(["mean", "std"]).mul(100).round(2)
    g.to_csv(OUT / "csv" / "ablation_ext.csv")
    print(g.to_string())
    log("done ->", LOG)


if __name__ == "__main__":
    main()
