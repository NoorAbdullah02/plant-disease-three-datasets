"""Transfer to a new crop: coffee leaves (BRACOL).

BRACOL contains arabica coffee leaves photographed with smartphones on a white background
(Krohling, Esgario & Ventura, Mendeley Data, 2019). Its five biotic-stress classes
(healthy, leaf miner, rust, phoma, cercospora) do not exist in PlantVillage, so a
zero-shot cross-dataset test is not possible here; what we can measure is how well a
PlantVillage-trained backbone transfers to a crop it has never seen.

Two settings, 10-100 % of the training split, two architectures, three seeds:
  B1  ImageNet -> BRACOL
  B2  ImageNet -> PlantVillage -> BRACOL   (backbone from the main study, new 5-way head)

Note on the data: the archive published on Mendeley is truncated. Its checksum matches the
one Mendeley lists, but it ends in the middle of a file, so 1,402 of the 1,747 leaf images
could be recovered. All results below use those 1,402 images.

Results -> results_field/runs_bracol.jsonl
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

import experiment_field_finetune as base
from experiment_field_finetune import (DEVICE, SEEDS, SPLIT_SEED, TEST_FRAC, VAL_FRAC, FRACTIONS,
                                       cache, log, predict, pv_dataframe, pv_split, scores, train)

ROOT = Path("/Research/Plant")
BRACOL = ROOT / "bracol" / "coffee-datasets" / "coffee-datasets" / "leaf"
OUT = ROOT / "results_field"
LOG = OUT / "runs_bracol.jsonl"
MODELS = os.environ.get("FIELD_MODELS", "resnet18,convnext_tiny").split(",")
CLASSES = ["healthy", "miner", "rust", "phoma", "cercospora"]


def bracol_frame():
    d = pd.read_csv(BRACOL / "dataset.csv")
    have = {int(f.split(".")[0]) for f in os.listdir(BRACOL / "images") if f.lower().endswith(".jpg")}
    d = d[d.id.isin(have) & (d.predominant_stress < 5)].copy()   # 5 = several stresses at once,
    #                                                              excluded like the multi-disease images of PP2020
    d["path"] = [str(BRACOL / "images" / f"{i}.jpg") for i in d.id]
    d["label"] = d.predominant_stress.astype(int)
    ok, bad = [], 0
    for p in d.path:                      # the last file of the truncated archive is unreadable
        try:
            Image.open(p).load(); ok.append(True)
        except Exception:
            ok.append(False); bad += 1
    if bad:
        print(f"    skipped {bad} unreadable image(s)", flush=True)
    return d[np.array(ok)][["path", "label"]].reset_index(drop=True)


def stratified_split(labels, seed=SPLIT_SEED):
    rng = np.random.RandomState(seed)
    test, order = [], {}
    for lab in sorted(np.unique(labels)):
        idx = np.where(labels == lab)[0]
        perm = rng.permutation(idx)
        n_test = int(round(len(perm) * TEST_FRAC))
        test.extend(perm[:n_test])
        order[lab] = perm[n_test:]
    return np.array(sorted(test)), order


def main():
    log("BRACOL transfer study | batch", base.BATCH, "| models", MODELS)
    df = bracol_frame()
    test_idx, order = stratified_split(df.label.values)
    log(f"BRACOL: {len(df)} images, {df.label.nunique()} classes | test {len(test_idx)}")
    log("  class counts: " + ", ".join(f"{CLASSES[k]} {v}" for k, v in df.label.value_counts().sort_index().items()))

    def subset(frac):
        tr, va = [], []
        for lab, idx in order.items():
            m = max(2, int(round(frac * len(idx))))
            k = max(1, int(round(VAL_FRAC * m)))
            tr.extend(idx[: m - k]); va.extend(idx[m - k: m])
        return np.array(sorted(tr)), np.array(sorted(va))

    log("caching images ...")
    X = cache(df.path.values, "BRACOL")
    y = df.label.values
    Xte, yte = X[test_idx], y[test_idx]
    all_labels = list(range(len(CLASSES)))

    # PlantVillage backbones from the PlantDoc study (38-way head is dropped, 5-way head is new)
    pv_states = {}
    for m in MODELS:
        for seed in SEEDS:
            ck = OUT / f"base_{m}_s{seed}.pt"
            if ck.exists():
                pv_states[(m, seed)] = torch.load(ck, map_location="cpu")
    log(f"PlantVillage backbones available: {len(pv_states)}")

    have = {json.loads(l)["run_id"] for l in open(LOG)} if LOG.exists() else set()
    for setting in ["B1_imagenet", "B2_pv_backbone"]:
        for model_name in MODELS:
            for frac in FRACTIONS:
                for seed in SEEDS:
                    rid = f"{setting}_{model_name}_f{frac:.2f}_s{seed}"
                    if rid in have:
                        continue
                    if setting == "B2_pv_backbone" and (model_name, seed) not in pv_states:
                        log(f"{rid}: no PlantVillage backbone, skipped")
                        continue
                    tr_i, va_i = subset(frac)
                    init = pv_states.get((model_name, seed)) if setting.startswith("B2") else None
                    log(f"{rid}: {len(tr_i)} train / {len(va_i)} val coffee images")
                    t0 = time.time()
                    net, info = train(model_name, len(CLASSES), X[tr_i], y[tr_i], X[va_i], y[va_i], seed,
                                      init_state=init, val_labels=sorted(np.unique(y[va_i])))
                    s = scores(yte, predict(net, Xte), all_labels)
                    rec = dict(run_id=rid, setting=setting, model=model_name, seed=seed, frac=frac,
                               n_train=int(len(tr_i)), n_test=int(len(test_idx)), batch=base.BATCH,
                               minutes=(time.time() - t0) / 60, best_epoch=info["best_epoch"],
                               **{f"bracol_{k}": v for k, v in s.items()})
                    with open(LOG, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    log(f"  saved {rid}: F1 {s['f1']*100:.2f} acc {s['acc']*100:.2f}")
                    del net; torch.cuda.empty_cache()

    R = pd.DataFrame([json.loads(l) for l in open(LOG)])
    g = R.groupby(["setting", "model", "frac"])[["bracol_f1", "bracol_acc"]].agg(["mean", "std"]).round(4)
    g.to_csv(OUT / "csv" / "bracol.csv")
    print(g.to_string())
    log("done ->", LOG)


if __name__ == "__main__":
    main()
