"""One model for all three datasets.

The label spaces are merged: 38 PlantVillage classes + 5 BRACOL coffee classes = 43 outputs.
Plant Pathology 2020 maps onto three of the PlantVillage apple classes and needs no new ones.
Training uses the training split of each dataset; the three test splits are held out and are
the same ones used by every other experiment here.

  ConvNeXt-Small (ImageNet-12k), 288 px, 25 epochs, strong augmentation, label smoothing 0.1,
  horizontal-flip test-time augmentation, ensemble of three seeds.

Each test set is scored with a masked arg-max over the classes it contains.
Results -> logs/runs_joint_all.jsonl (runs already recorded are skipped).
"""
import os
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

import common as C
from experiment_pp2020 import pp_frame, stratified_split as pp_split
from experiment_bracol import bracol_frame, stratified_split as br_split

LOG = C.LOGS / "runs_joint_all.jsonl"
CKPT = C.REPO / "checkpoints"
CKPT.mkdir(exist_ok=True)

MODEL = os.environ.get("JOINT_MODEL", "convnext_small.in12k_ft_in1k")
IMG = int(os.environ.get("JOINT_IMG", 288))
EPOCHS = int(os.environ.get("JOINT_EPOCHS", 25))
BATCH = int(os.environ.get("JOINT_BATCH", 24))
LR = float(os.environ.get("JOINT_LR", 1e-4))
COFFEE = ["coffee___healthy", "coffee___leaf_miner", "coffee___rust", "coffee___phoma", "coffee___cercospora"]


def main():
    C.log(f"joint model | {MODEL} | {IMG} px | batch {BATCH} | {EPOCHS} epochs")
    C.IMG_SIZE = IMG                       # the image cache is built at the joint resolution
    C.load_rgb.__defaults__ = (IMG,)

    df_pv, pv_classes = C.pv_dataframe()
    pv_test, pv_tr, pv_va = C.pv_split(df_pv)
    pp = pp_frame(pv_classes)
    pp_test_i, pp_order = pp_split(pp.label.values)
    br = bracol_frame()
    br_test_i, br_order = br_split(br.label.values)
    classes = pv_classes + COFFEE
    br_offset = len(pv_classes)
    C.log(f"label space: {len(classes)} classes ({len(pv_classes)} PlantVillage + {len(COFFEE)} coffee)")

    def split_pool(order):
        tr, va = [], []
        for lab, idx in order.items():
            k = max(1, int(round(C.VAL_FRAC * len(idx))))
            va.extend(idx[:k]); tr.extend(idx[k:])
        return np.array(sorted(tr)), np.array(sorted(va))

    pp_tr, pp_va = split_pool(pp_order)
    br_tr, br_va = split_pool(br_order)
    C.log(f"training images: PlantVillage {len(pv_tr)} | PP2020 {len(pp_tr)} | BRACOL {len(br_tr)}")
    C.log(f"test images:     PlantVillage {len(pv_test)} | PP2020 {len(pp_test_i)} | BRACOL {len(br_test_i)}")

    C.log("caching images ...")
    Xpv_tr = C.cache(df_pv.path.values[pv_tr], "PlantVillage train")
    Xpv_va = C.cache(df_pv.path.values[pv_va], "PlantVillage val")
    Xpv_te = C.cache(df_pv.path.values[pv_test], "PlantVillage test")
    Xpp = C.cache(pp.path.values, "Plant Pathology 2020")
    Xbr = C.cache(br.path.values, "BRACOL")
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

    have = C.done_runs(LOG)
    ens = {"pv": [], "pp": [], "br": []}
    for seed in C.SEEDS:
        rid = f"JOINTALL_s{seed}"
        ck = CKPT / f"joint_all_{MODEL.split('.')[0]}_{IMG}_s{seed}.pt"
        net = timm.create_model(MODEL, pretrained=True, num_classes=len(classes))
        if ck.exists():
            net.load_state_dict(torch.load(ck, map_location="cpu"))
            net = net.to(C.DEVICE).to(memory_format=torch.channels_last)
            C.log(f"seed {seed}: cached weights loaded")
        else:
            C.set_seed(seed)
            net = net.to(C.DEVICE).to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.05)
            steps = max(1, len(ytr) // BATCH)
            total, warm = steps * EPOCHS, steps
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: (s + 1) / warm if s < warm else
                0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
            crit = nn.CrossEntropyLoss(label_smoothing=0.1)
            g = torch.Generator(device=C.DEVICE).manual_seed(seed)
            gcpu = torch.Generator().manual_seed(seed)
            best, best_state, t0 = -1.0, None, time.time()
            for ep in range(1, EPOCHS + 1):
                net.train()
                perm = torch.randperm(len(ytr), generator=gcpu).numpy()
                tot = 0.0
                for st in range(steps):
                    idx = perm[st * BATCH:(st + 1) * BATCH]
                    xb = C.put(Xtr[idx], True, g)
                    yb = torch.from_numpy(ytr[idx]).to(C.DEVICE)
                    with torch.autocast("cuda", dtype=C.AMP_DTYPE, enabled=C.DEVICE.type == "cuda"):
                        loss = crit(net(xb), yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward(); opt.step(); sched.step()
                    tot += loss.detach().item()
                vf1 = f1_score(yva, C.logits(net, Xva, tta=False).argmax(1).numpy(),
                               average="macro", zero_division=0)
                C.log(f"  seed {seed} epoch {ep:2d}: loss {tot/steps:.3f} val-F1 {vf1*100:.2f} "
                      f"({(time.time()-t0)/60:.1f} min)")
                if vf1 > best:
                    best, best_state = float(vf1), {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.load_state_dict(best_state)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, ck)

        lpv, lpp, lbr = C.logits(net, Xpv_te), C.logits(net, Xpp_te), C.logits(net, Xbr_te)
        ens["pv"].append(lpv); ens["pp"].append(lpp); ens["br"].append(lbr)
        if rid not in have:
            C.record(LOG, dict(run_id=rid, model=MODEL, img=IMG, seed=seed, epochs=EPOCHS, n_classes=len(classes),
                               **{f"pv_{k}": v for k, v in C.scores(ypv_te, C.masked_pred(lpv, pv_labels), pv_labels).items()},
                               **{f"pp_{k}": v for k, v in C.scores(ypp_te, C.masked_pred(lpp, pp_labels), pp_labels).items()},
                               **{f"br_{k}": v for k, v in C.scores(ybr_te, C.masked_pred(lbr, br_labels), br_labels).items()}))
        C.log(f"  seed {seed} done")
        del net; torch.cuda.empty_cache()

    if len(ens["pv"]) == len(C.SEEDS) and "JOINTALL_ENSEMBLE" not in have:
        e = {k: torch.stack(v).mean(0) for k, v in ens.items()}
        rec = dict(run_id="JOINTALL_ENSEMBLE", model=MODEL, img=IMG, seed=-1, epochs=EPOCHS, n_classes=len(classes),
                   **{f"pv_{k}": v for k, v in C.scores(ypv_te, C.masked_pred(e["pv"], pv_labels), pv_labels).items()},
                   **{f"pp_{k}": v for k, v in C.scores(ypp_te, C.masked_pred(e["pp"], pp_labels), pp_labels).items()},
                   **{f"br_{k}": v for k, v in C.scores(ybr_te, C.masked_pred(e["br"], br_labels), br_labels).items()})
        C.record(LOG, rec)
        C.log(f"ENSEMBLE: PlantVillage F1 {rec['pv_f1']*100:.2f} acc {rec['pv_acc']*100:.2f} | "
              f"PP2020 F1 {rec['pp_f1']*100:.2f} acc {rec['pp_acc']*100:.2f} | "
              f"BRACOL F1 {rec['br_f1']*100:.2f} acc {rec['br_acc']*100:.2f}")

    R = pd.DataFrame([__import__("json").loads(l) for l in open(LOG)])
    print(R[["run_id", "pv_f1", "pp_f1", "br_f1"]].round(4).to_string(index=False))
    C.log("done ->", LOG)


if __name__ == "__main__":
    main()
