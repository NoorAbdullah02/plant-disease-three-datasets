"""Best-effort run: one model trained jointly on PlantVillage + PlantDoc + Plant Pathology 2020.

Everything that can honestly raise field accuracy is used here:
  * a stronger backbone (ConvNeXt-Small, ImageNet-12k -> 1k) instead of ConvNeXt-Tiny
  * 288 px input instead of 224
  * joint training on all three training splits (one 38-way classifier), so laboratory data
    keeps helping and the model does not forget it
  * strong augmentation, 25 epochs
  * horizontal-flip test-time augmentation
  * an ensemble of the three seeds (logit average)

Evaluated on the three held-out test sets that were never trained on:
  PlantVillage test (10,858), PlantDoc test (252, official), Plant Pathology 2020 test (345, ours).

NOTE: training on the PlantDoc / Plant Pathology training splits makes these in-domain
results, not cross-dataset results. The zero-shot cross-dataset numbers of the paper are
unaffected and are reported separately.

Results -> results_field/runs_joint.jsonl
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

import experiment_field_finetune as base
from experiment_field_finetune import (DEVICE, SPLIT_SEED, VAL_FRAC, cache, log, prep, pv_dataframe,
                                       pv_split, scores, set_seed)
from experiment_field_pp2020 import pp_frame, stratified_split

ROOT = Path("/Research/Plant")
OUT = ROOT / "results_field"
LOG = OUT / "runs_joint.jsonl"
PLANTDOC_TRAIN, PLANTDOC_TEST = ROOT / "archive" / "train", ROOT / "archive" / "test"

MODEL = os.environ.get("JOINT_MODEL", "convnext_small.in12k_ft_in1k")
IMG = int(os.environ.get("JOINT_IMG", 288))
EPOCHS = int(os.environ.get("JOINT_EPOCHS", 25))
BATCH = int(os.environ.get("JOINT_BATCH", 24))
LR = float(os.environ.get("JOINT_LR", 1e-4))
SEEDS = [0, 1, 2]
AMP = torch.bfloat16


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
    return ((x - base.MEAN) / base.STD).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def logits(net, X, bs=48, tta=True):
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = put(X[i:i + bs], False)
        with torch.autocast("cuda", dtype=AMP, enabled=DEVICE.type == "cuda"):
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


def main():
    log(f"joint best-effort run | model {MODEL} | {IMG} px | batch {BATCH} | {EPOCHS} epochs")
    base.IMG_SIZE = IMG
    base.load_rgb.__defaults__ = (IMG,)

    df_pv, classes = pv_dataframe()
    pv_test, pv_tr, pv_va = pv_split(df_pv)
    pdoc_tr = base.plantdoc_frame(PLANTDOC_TRAIN, classes)
    pdoc_te = base.plantdoc_frame(PLANTDOC_TEST, classes)
    pp = pp_frame(classes)
    pp_test_idx, pp_order = stratified_split(pp.label.values)
    pp_pool = np.concatenate([v for v in pp_order.values()])

    # field training/validation split (same 85/15 rule as everywhere else)
    rng = np.random.RandomState(SPLIT_SEED)
    def split_idx(labels, idx):
        tr, va = [], []
        for lab in np.unique(labels[idx]):
            k = idx[labels[idx] == lab]
            k = rng.permutation(k)
            n_va = max(1, int(round(VAL_FRAC * len(k))))
            va.extend(k[:n_va]); tr.extend(k[n_va:])
        return np.array(sorted(tr)), np.array(sorted(va))
    pdoc_tr_i, pdoc_va_i = split_idx(pdoc_tr.label.values, np.arange(len(pdoc_tr)))
    pp_tr_i, pp_va_i = split_idx(pp.label.values, pp_pool)

    log("caching images ...")
    Xpv_tr = cache(df_pv.path.values[pv_tr], "PV train")
    Xpv_va = cache(df_pv.path.values[pv_va], "PV val")
    Xpv_te = cache(df_pv.path.values[pv_test], "PV test")
    Xpd = cache(pdoc_tr.path.values, "PlantDoc train pool")
    Xpd_te = cache(pdoc_te.path.values, "PlantDoc test")
    Xpp = cache(pp.path.values, "Plant Pathology 2020")

    ypv_tr, ypv_va, ypv_te = (df_pv.label.values[i] for i in (pv_tr, pv_va, pv_test))
    ypd, ypd_te = pdoc_tr.label.values, pdoc_te.label.values
    ypp = pp.label.values

    Xtr = torch.cat([Xpv_tr, Xpd[pdoc_tr_i], Xpp[pp_tr_i]])
    ytr = np.concatenate([ypv_tr, ypd[pdoc_tr_i], ypp[pp_tr_i]])
    Xva = torch.cat([Xpv_va, Xpd[pdoc_va_i], Xpp[pp_va_i]])
    yva = np.concatenate([ypv_va, ypd[pdoc_va_i], ypp[pp_va_i]])
    del Xpv_tr, Xpv_va          # the copies inside Xtr/Xva are enough
    import gc; gc.collect()
    log(f"joint training set: {len(ytr)} images "
        f"(PV {len(ypv_tr)}, PlantDoc {len(pdoc_tr_i)}, PP2020 {len(pp_tr_i)}) | val {len(yva)}")

    pd_allowed = sorted(set(ypd) | set(ypd_te))
    pp_allowed = sorted(np.unique(ypp))
    Xpp_te, ypp_te = Xpp[pp_test_idx], ypp[pp_test_idx]

    have = {json.loads(l)["run_id"] for l in open(LOG)} if LOG.exists() else set()
    ens = {"pv": [], "pd": [], "pp": []}
    for seed in SEEDS:
        rid = f"JOINT_{MODEL}_{IMG}_s{seed}"
        ck = OUT / f"joint_{MODEL.split('.')[0]}_{IMG}_s{seed}.pt"
        net = timm.create_model(MODEL, pretrained=True, num_classes=len(classes))
        if ck.exists():
            net.load_state_dict(torch.load(ck, map_location="cpu"))
            net = net.to(DEVICE).to(memory_format=torch.channels_last)
            log(f"seed {seed}: loaded cached weights")
        else:
            set_seed(seed)
            net = net.to(DEVICE).to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.05)
            steps = max(1, len(ytr) // BATCH)
            total, warm = steps * EPOCHS, steps
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: (s + 1) / warm if s < warm else
                0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
            crit = nn.CrossEntropyLoss(label_smoothing=0.1)
            g = torch.Generator(device=DEVICE).manual_seed(seed)
            gc = torch.Generator().manual_seed(seed)
            best, best_state, t0 = -1.0, None, time.time()
            for ep in range(1, EPOCHS + 1):
                net.train()
                perm = torch.randperm(len(ytr), generator=gc).numpy()
                tot = 0.0
                for st in range(steps):
                    idx = perm[st * BATCH:(st + 1) * BATCH]
                    xb = put(Xtr[idx], True, g)
                    yb = torch.from_numpy(ytr[idx]).to(DEVICE)
                    with torch.autocast("cuda", dtype=AMP, enabled=DEVICE.type == "cuda"):
                        loss = crit(net(xb), yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward(); opt.step(); sched.step()
                    tot += loss.detach().item()
                from sklearn.metrics import f1_score
                vf1 = f1_score(yva, logits(net, Xva, tta=False).argmax(1).numpy(), average="macro", zero_division=0)
                log(f"  seed {seed} epoch {ep:2d}: loss {tot/steps:.3f} val-F1 {vf1*100:.2f} "
                    f"({(time.time()-t0)/60:.1f} min)")
                if vf1 > best:
                    best, best_state = float(vf1), {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.load_state_dict(best_state)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, ck)

        lpv, lpd, lpp = logits(net, Xpv_te), logits(net, Xpd_te), logits(net, Xpp_te)
        ens["pv"].append(lpv); ens["pd"].append(lpd); ens["pp"].append(lpp)
        rec = dict(run_id=rid, model=MODEL, img=IMG, seed=seed, epochs=EPOCHS,
                   **{f"pv_{k}": v for k, v in scores(ypv_te, masked_pred(lpv), list(range(len(classes)))).items()},
                   **{f"pd_{k}": v for k, v in scores(ypd_te, masked_pred(lpd, pd_allowed), sorted(np.unique(ypd_te))).items()},
                   **{f"pp_{k}": v for k, v in scores(ypp_te, masked_pred(lpp, pp_allowed), pp_allowed).items()})
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"  seed {seed}: PV F1 {rec['pv_f1']*100:.2f} | PlantDoc F1 {rec['pd_f1']*100:.2f} "
            f"acc {rec['pd_acc']*100:.2f} | PP2020 F1 {rec['pp_f1']*100:.2f} acc {rec['pp_acc']*100:.2f}")
        del net; torch.cuda.empty_cache()

    if len(ens["pv"]) == len(SEEDS):
        e = {k: torch.stack(v).mean(0) for k, v in ens.items()}
        rec = dict(run_id=f"JOINT_{MODEL}_{IMG}_ENSEMBLE", model=MODEL, img=IMG, seed=-1, epochs=EPOCHS,
                   **{f"pv_{k}": v for k, v in scores(ypv_te, masked_pred(e["pv"]), list(range(len(classes)))).items()},
                   **{f"pd_{k}": v for k, v in scores(ypd_te, masked_pred(e["pd"], pd_allowed), sorted(np.unique(ypd_te))).items()},
                   **{f"pp_{k}": v for k, v in scores(ypp_te, masked_pred(e["pp"], pp_allowed), pp_allowed).items()})
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"ENSEMBLE: PV F1 {rec['pv_f1']*100:.2f} | PlantDoc F1 {rec['pd_f1']*100:.2f} "
            f"acc {rec['pd_acc']*100:.2f} | PP2020 F1 {rec['pp_f1']*100:.2f} acc {rec['pp_acc']*100:.2f}")
    log("done ->", LOG)


if __name__ == "__main__":
    main()
