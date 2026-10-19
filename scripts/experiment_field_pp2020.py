"""Experiment E2: the field fine-tuning study repeated on Plant Pathology 2020.

Plant Pathology 2020 has no public test labels, so we split its 1,730 labeled
single-disease images ourselves: 20 % per class as a fixed test set (seed 42), the rest
as a training pool with 15 % held out for validation. Settings are the same as for
PlantDoc:

  F1  PlantVillage only, orchard images never seen        (zero-shot baseline)
  F2  ImageNet -> Plant Pathology 2020
  F3  ImageNet -> PlantVillage -> Plant Pathology 2020

with 10, 25, 50 and 100 % of the field training pool, two architectures, three seeds.
Results go to results_field/runs_pp2020.jsonl (existing runs are skipped).
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

import experiment_field_finetune as base
from experiment_field_finetune import (DEVICE, SEEDS, SPLIT_SEED, VAL_FRAC, TEST_FRAC, FRACTIONS,
                                       cache, log, predict, pv_dataframe, pv_split, scores, train)

ROOT = Path("/Research/Plant")
PP = ROOT / "plant-pathology-2020-fgvc7"
OUT = ROOT / "results_field"
LOG = OUT / "runs_pp2020.jsonl"
MODELS = os.environ.get("FIELD_MODELS", "resnet18,convnext_tiny").split(",")
PP_TO_PV = {"healthy": "Apple___healthy", "rust": "Apple___Cedar_apple_rust", "scab": "Apple___Apple_scab"}


def pp_frame(classes):
    lab = pd.read_csv(PP / "train.csv")
    lab = lab[lab.multiple_diseases == 0]
    rows = []
    for r in lab.itertuples():
        for col, pv in PP_TO_PV.items():
            if getattr(r, col) == 1:
                rows.append((str(PP / "images" / f"{r.image_id}.jpg"), classes.index(pv)))
    return pd.DataFrame(rows, columns=["path", "label"])


def stratified_split(labels, seed=SPLIT_SEED):
    """20 % per class as test; the rest in a fixed order so subsets are nested."""
    rng = np.random.RandomState(seed)
    test, order = [], {}
    for lab in sorted(np.unique(labels)):
        idx = np.where(labels == lab)[0]
        perm = rng.permutation(idx)
        n_test = int(round(len(perm) * TEST_FRAC))
        test.extend(perm[:n_test])
        order[lab] = perm[n_test:]
    return np.array(sorted(test)), order


def done_runs():
    return {json.loads(l)["run_id"] for l in open(LOG)} if LOG.exists() else set()


def record(d):
    with open(LOG, "a") as f:
        f.write(json.dumps(d) + "\n")
    log("  saved", d["run_id"], "pp_f1 %.3f" % d["pp_f1"], "pv_f1 %.3f" % d["pv_f1"])


def main():
    log("device:", DEVICE, "| batch", base.BATCH, "| models", MODELS)
    df_pv, classes = pv_dataframe()
    pv_test, pv_tr, pv_va = pv_split(df_pv)
    pp = pp_frame(classes)
    test_idx, order = stratified_split(pp.label.values)
    allowed = sorted(pp.label.unique())
    log(f"Plant Pathology 2020: {len(pp)} images, {len(allowed)} classes | test {len(test_idx)}")

    def subset(frac):
        tr, va = [], []
        for lab, idx in order.items():
            m = max(2, int(round(frac * len(idx))))
            k = max(1, int(round(VAL_FRAC * m)))
            tr.extend(idx[: m - k]); va.extend(idx[m - k: m])
        return np.array(sorted(tr)), np.array(sorted(va))

    log("caching images ...")
    Xpv_tr = cache(df_pv.path.values[pv_tr], "PV train")
    Xpv_va = cache(df_pv.path.values[pv_va], "PV val")
    Xpv_te = cache(df_pv.path.values[pv_test], "PV test")
    Xpp = cache(pp.path.values, "Plant Pathology 2020")
    ypv_tr, ypv_va, ypv_te = (df_pv.label.values[i] for i in (pv_tr, pv_va, pv_test))
    ypp = pp.label.values
    Xpp_te, ypp_te = Xpp[test_idx], ypp[test_idx]

    have = done_runs()
    base_states = {}
    for model_name in MODELS:
        for seed in SEEDS:
            ck = OUT / f"base_{model_name}_s{seed}.pt"          # reuse the PlantDoc study's base models
            if ck.exists():
                base_states[(model_name, seed)] = torch.load(ck, map_location="cpu")
            rid = f"F1_{model_name}_s{seed}"
            if rid in have:
                continue
            t0 = time.time()
            if (model_name, seed) not in base_states:
                log(f"training PlantVillage base model {model_name} seed {seed}")
                net, _ = train(model_name, len(classes), Xpv_tr, ypv_tr, Xpv_va, ypv_va, seed)
                state = {k: v.cpu() for k, v in net.state_dict().items()}
                torch.save(state, ck)
                base_states[(model_name, seed)] = state
            else:
                net = timm.create_model(model_name, pretrained=False, num_classes=len(classes))
                net.load_state_dict(base_states[(model_name, seed)])
                net = net.to(DEVICE).to(memory_format=torch.channels_last)
            pp_s = scores(ypp_te, predict(net, Xpp_te, allowed), allowed)
            pv_s = scores(ypv_te, predict(net, Xpv_te), list(range(len(classes))))
            record(dict(run_id=rid, setting="F1_zeroshot", model=model_name, seed=seed, frac=0.0,
                        n_field_train=0, n_test=int(len(test_idx)), batch=base.BATCH,
                        minutes=(time.time() - t0) / 60,
                        **{f"pp_{k}": v for k, v in pp_s.items()}, **{f"pv_{k}": v for k, v in pv_s.items()}))
            del net; torch.cuda.empty_cache()

    for setting in ["F2_field_only", "F3_pv_then_field"]:
        for model_name in MODELS:
            for frac in FRACTIONS:
                for seed in SEEDS:
                    rid = f"{setting}_{model_name}_f{frac:.2f}_s{seed}"
                    if rid in have:
                        continue
                    tr_i, va_i = subset(frac)
                    init = base_states[(model_name, seed)] if setting.startswith("F3") else None
                    log(f"{rid}: {len(tr_i)} train / {len(va_i)} val orchard images")
                    t0 = time.time()
                    net, info = train(model_name, len(classes), Xpp[tr_i], ypp[tr_i], Xpp[va_i], ypp[va_i],
                                      seed, init_state=init, val_labels=sorted(np.unique(ypp[va_i])))
                    pp_s = scores(ypp_te, predict(net, Xpp_te, allowed), allowed)
                    pv_s = scores(ypv_te, predict(net, Xpv_te), list(range(len(classes))))
                    record(dict(run_id=rid, setting=setting, model=model_name, seed=seed, frac=frac,
                                n_field_train=int(len(tr_i)), n_test=int(len(test_idx)), batch=base.BATCH,
                                minutes=(time.time() - t0) / 60, best_epoch=info["best_epoch"],
                                **{f"pp_{k}": v for k, v in pp_s.items()}, **{f"pv_{k}": v for k, v in pv_s.items()}))
                    del net; torch.cuda.empty_cache()

    R = pd.DataFrame([json.loads(l) for l in open(LOG)])
    g = R.groupby(["setting", "model", "frac"])[["pp_f1", "pp_acc", "pv_f1"]].agg(["mean", "std"]).round(4)
    g.to_csv(OUT / "csv" / "field_finetune_pp2020.csv")
    print(g.to_string())
    log("done ->", LOG)


if __name__ == "__main__":
    main()
