"""One model for all three datasets: PlantVillage + Plant Pathology 2020 + BRACOL (coffee).

The label spaces are merged: 38 PlantVillage classes + 5 BRACOL coffee classes = 43 outputs.
Plant Pathology 2020 maps onto three of the PlantVillage apple classes, so it needs no new ones.
Training uses the training split of each dataset; every test split is held out and is the same
one used everywhere else in this project.

  ConvNeXt-Small (ImageNet-12k), 288 px, 25 epochs, strong augmentation, label smoothing,
  flip test-time augmentation, ensemble of three seeds.

Evaluation uses a masked arg-max over the classes that exist in each test set, exactly as in
the other experiments. Results -> results_nopd/runs_joint_all.jsonl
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

import experiment_field_finetune as base
from experiment_field_finetune import DEVICE, SPLIT_SEED, VAL_FRAC, cache, log, pv_dataframe, pv_split, scores, set_seed
from experiment_field_pp2020 import pp_frame, stratified_split as pp_split
from experiment_bracol import bracol_frame, stratified_split as br_split
from experiment_joint_best import logits, masked_pred, put, strong_aug

ROOT = Path("/Research/Plant")
OUT = ROOT / "results_nopd"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "runs_joint_all.jsonl"

MODEL = os.environ.get("JOINT_MODEL", "convnext_small.in12k_ft_in1k")
IMG = int(os.environ.get("JOINT_IMG", 288))
EPOCHS = int(os.environ.get("JOINT_EPOCHS", 25))
BATCH = int(os.environ.get("JOINT_BATCH", 24))
LR = float(os.environ.get("JOINT_LR", 1e-4))
SEEDS = [0, 1, 2]
AMP = torch.bfloat16
COFFEE = ["coffee___healthy", "coffee___leaf_miner", "coffee___rust", "coffee___phoma", "coffee___cercospora"]


def main():
    log(f"joint model for all three datasets | {MODEL} | {IMG} px | batch {BATCH} | {EPOCHS} epochs")
    base.IMG_SIZE = IMG
    base.load_rgb.__defaults__ = (IMG,)

    df_pv, pv_classes = pv_dataframe()
    pv_test, pv_tr, pv_va = pv_split(df_pv)
    pp = pp_frame(pv_classes)
    pp_test_i, pp_order = pp_split(pp.label.values)
    br = bracol_frame()
    br_test_i, br_order = br_split(br.label.values)
    classes = pv_classes + COFFEE                      # 38 + 5 = 43
    br_offset = len(pv_classes)
    log(f"label space: {len(classes)} classes ({len(pv_classes)} PlantVillage + {len(COFFEE)} coffee)")

    rng = np.random.RandomState(SPLIT_SEED)

    def split_pool(order):
        tr, va = [], []
        for lab, idx in order.items():
            k = max(1, int(round(VAL_FRAC * len(idx))))
            va.extend(idx[:k]); tr.extend(idx[k:])
        return np.array(sorted(tr)), np.array(sorted(va))

    pp_tr, pp_va = split_pool(pp_order)
    br_tr, br_va = split_pool(br_order)
    log(f"training images: PV {len(pv_tr)} | PP2020 {len(pp_tr)} | BRACOL {len(br_tr)}")
    log(f"test images:     PV {len(pv_test)} | PP2020 {len(pp_test_i)} | BRACOL {len(br_test_i)}")

    log("caching images ...")
    Xpv_tr = cache(df_pv.path.values[pv_tr], "PV train")
    Xpv_va = cache(df_pv.path.values[pv_va], "PV val")
    Xpv_te = cache(df_pv.path.values[pv_test], "PV test")
    Xpp = cache(pp.path.values, "Plant Pathology 2020")
    Xbr = cache(br.path.values, "BRACOL")
    ypv_tr, ypv_va, ypv_te = (df_pv.label.values[i] for i in (pv_tr, pv_va, pv_test))
    ypp, ybr = pp.label.values, br.label.values + br_offset

    Xtr = torch.cat([Xpv_tr, Xpp[pp_tr], Xbr[br_tr]])
    ytr = np.concatenate([ypv_tr, ypp[pp_tr], ybr[br_tr]])
    Xva = torch.cat([Xpv_va, Xpp[pp_va], Xbr[br_va]])
    yva = np.concatenate([ypv_va, ypp[pp_va], ybr[br_va]])
    del Xpv_tr, Xpv_va
    import gc; gc.collect()

    Xpp_te, ypp_te = Xpp[pp_test_i], ypp[pp_test_i]
    Xbr_te, ybr_te = Xbr[br_test_i], ybr[br_test_i]
    pv_labels = list(range(len(pv_classes)))
    pp_labels = sorted(np.unique(ypp))
    br_labels = sorted(np.unique(ybr))

    have = {json.loads(l)["run_id"] for l in open(LOG)} if LOG.exists() else set()
    ens = {"pv": [], "pp": [], "br": []}
    for seed in SEEDS:
        rid = f"JOINTALL_s{seed}"
        ck = OUT / f"joint_all_{MODEL.split('.')[0]}_{IMG}_s{seed}.pt"
        net = timm.create_model(MODEL, pretrained=True, num_classes=len(classes))
        if ck.exists():
            net.load_state_dict(torch.load(ck, map_location="cpu"))
            net = net.to(DEVICE).to(memory_format=torch.channels_last)
            log(f"seed {seed}: cached weights loaded")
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
            gc_ = torch.Generator().manual_seed(seed)
            best, best_state, t0 = -1.0, None, time.time()
            from sklearn.metrics import f1_score
            for ep in range(1, EPOCHS + 1):
                net.train()
                perm = torch.randperm(len(ytr), generator=gc_).numpy()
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
                vf1 = f1_score(yva, logits(net, Xva, tta=False).argmax(1).numpy(), average="macro", zero_division=0)
                log(f"  seed {seed} epoch {ep:2d}: loss {tot/steps:.3f} val-F1 {vf1*100:.2f} ({(time.time()-t0)/60:.1f} min)")
                if vf1 > best:
                    best, best_state = float(vf1), {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.load_state_dict(best_state)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, ck)

        lpv, lpp, lbr = logits(net, Xpv_te), logits(net, Xpp_te), logits(net, Xbr_te)
        ens["pv"].append(lpv); ens["pp"].append(lpp); ens["br"].append(lbr)
        rec = dict(run_id=rid, model=MODEL, img=IMG, seed=seed, epochs=EPOCHS, n_classes=len(classes),
                   **{f"pv_{k}": v for k, v in scores(ypv_te, masked_pred(lpv, pv_labels), pv_labels).items()},
                   **{f"pp_{k}": v for k, v in scores(ypp_te, masked_pred(lpp, pp_labels), pp_labels).items()},
                   **{f"br_{k}": v for k, v in scores(ybr_te, masked_pred(lbr, br_labels), br_labels).items()})
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"  seed {seed}: PV {rec['pv_f1']*100:.2f} | PP2020 {rec['pp_f1']*100:.2f} | BRACOL {rec['br_f1']*100:.2f}")
        del net; torch.cuda.empty_cache()

    if len(ens["pv"]) == len(SEEDS):
        e = {k: torch.stack(v).mean(0) for k, v in ens.items()}
        rec = dict(run_id="JOINTALL_ENSEMBLE", model=MODEL, img=IMG, seed=-1, epochs=EPOCHS, n_classes=len(classes),
                   **{f"pv_{k}": v for k, v in scores(ypv_te, masked_pred(e["pv"], pv_labels), pv_labels).items()},
                   **{f"pp_{k}": v for k, v in scores(ypp_te, masked_pred(e["pp"], pp_labels), pp_labels).items()},
                   **{f"br_{k}": v for k, v in scores(ybr_te, masked_pred(e["br"], br_labels), br_labels).items()})
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"ENSEMBLE: PV F1 {rec['pv_f1']*100:.2f} acc {rec['pv_acc']*100:.2f} | "
            f"PP2020 F1 {rec['pp_f1']*100:.2f} acc {rec['pp_acc']*100:.2f} | "
            f"BRACOL F1 {rec['br_f1']*100:.2f} acc {rec['br_acc']*100:.2f}")
    log("done ->", LOG)


if __name__ == "__main__":
    main()
