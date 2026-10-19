"""Transfer to a new crop: BRACOL coffee leaves.

BRACOL's five biotic-stress classes (healthy, leaf miner, rust, phoma, cercospora) do not
exist in PlantVillage, so a zero-shot test is impossible; what is measured here is how well
a PlantVillage-trained backbone transfers to a crop it has never seen. The 38-way head is
dropped and a new 5-way head is trained.

  B1  ImageNet            -> BRACOL
  B2  ImageNet -> PlantVillage -> BRACOL   (backbone from the PlantVillage runs)

with 10, 25, 50 and 100 % of the training split, two architectures and three seeds (48 runs).

Data note: the archive published on Mendeley is truncated. Its SHA-256 matches the published
value, but it ends inside a file, so 1,402 of the 1,747 leaf images can be recovered. The
sixth label value marks leaves with several stresses at once and is excluded, like the
multi-disease images of Plant Pathology 2020.

Results -> logs/runs_bracol.jsonl (runs already recorded are skipped).
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

import common as C

LOG = C.LOGS / "runs_bracol.jsonl"
CKPT = C.REPO / "checkpoints"
MODELS = os.environ.get("MODELS", "resnet18,convnext_tiny").split(",")
CLASSES = ["healthy", "miner", "rust", "phoma", "cercospora"]


def bracol_frame():
    d = pd.read_csv(C.BRACOL_DIR / "dataset.csv")
    have = {int(f.split(".")[0]) for f in os.listdir(C.BRACOL_DIR / "images") if f.lower().endswith(".jpg")}
    d = d[d.id.isin(have) & (d.predominant_stress < 5)].copy()      # 5 = several stresses at once
    d["path"] = [str(C.BRACOL_DIR / "images" / f"{i}.jpg") for i in d.id]
    d["label"] = d.predominant_stress.astype(int)
    ok, bad = [], 0
    for p in d.path:                       # the last file of the truncated archive is unreadable
        try:
            Image.open(p).load(); ok.append(True)
        except Exception:
            ok.append(False); bad += 1
    if bad:
        print(f"    skipped {bad} unreadable image(s)", flush=True)
    return d[np.array(ok)][["path", "label"]].reset_index(drop=True)


def stratified_split(labels, seed=C.SPLIT_SEED):
    rng = np.random.RandomState(seed)
    test, order = [], {}
    for lab in sorted(np.unique(labels)):
        idx = np.where(labels == lab)[0]
        perm = rng.permutation(idx)
        n_test = int(round(len(perm) * C.TEST_FRAC))
        test.extend(perm[:n_test])
        order[lab] = perm[n_test:]
    return np.array(sorted(test)), order


def main():
    C.log("BRACOL transfer study | batch", C.BATCH, "| models", MODELS)
    df = bracol_frame()
    test_idx, order = stratified_split(df.label.values)
    C.log(f"BRACOL: {len(df)} images, {df.label.nunique()} classes | test {len(test_idx)}")
    C.log("  class counts: " + ", ".join(f"{CLASSES[k]} {v}" for k, v in df.label.value_counts().sort_index().items()))

    def subset(frac):
        tr, va = [], []
        for lab, idx in order.items():
            m = max(2, int(round(frac * len(idx))))
            k = max(1, int(round(C.VAL_FRAC * m)))
            tr.extend(idx[: m - k]); va.extend(idx[m - k: m])
        return np.array(sorted(tr)), np.array(sorted(va))

    C.log("caching images ...")
    X = C.cache(df.path.values, "BRACOL")
    y = df.label.values
    Xte, yte = X[test_idx], y[test_idx]
    all_labels = list(range(len(CLASSES)))

    pv_states = {}
    for m in MODELS:
        for seed in C.SEEDS:
            ck = CKPT / f"plantvillage_{m}_s{seed}.pt"
            if ck.exists():
                pv_states[(m, seed)] = torch.load(ck, map_location="cpu")
    C.log(f"PlantVillage backbones available: {len(pv_states)} "
          f"(run experiment_pp2020.py first if this is 0)")

    have = C.done_runs(LOG)
    for setting in ["B1_imagenet", "B2_pv_backbone"]:
        for model_name in MODELS:
            for frac in C.FRACTIONS:
                for seed in C.SEEDS:
                    rid = f"{setting}_{model_name}_f{frac:.2f}_s{seed}"
                    if rid in have:
                        continue
                    if setting == "B2_pv_backbone" and (model_name, seed) not in pv_states:
                        C.log(f"{rid}: no PlantVillage backbone, skipped")
                        continue
                    tr_i, va_i = subset(frac)
                    init = pv_states.get((model_name, seed)) if setting.startswith("B2") else None
                    C.log(f"{rid}: {len(tr_i)} train / {len(va_i)} val coffee images")
                    t0 = time.time()
                    net, info = C.train(model_name, len(CLASSES), X[tr_i], y[tr_i], X[va_i], y[va_i], seed,
                                        init_state=init, val_labels=sorted(np.unique(y[va_i])))
                    s = C.scores(yte, C.predict(net, Xte), all_labels)
                    C.record(LOG, dict(run_id=rid, setting=setting, model=model_name, seed=seed, frac=frac,
                                       n_train=int(len(tr_i)), n_test=int(len(test_idx)), batch=C.BATCH,
                                       minutes=(time.time() - t0) / 60, best_epoch=info["best_epoch"],
                                       **{f"bracol_{k}": v for k, v in s.items()}))
                    C.log(f"  saved {rid}: F1 {s['f1']*100:.2f} acc {s['acc']*100:.2f}")
                    del net; torch.cuda.empty_cache()

    R = pd.DataFrame([__import__("json").loads(l) for l in open(LOG)])
    print(R.groupby(["setting", "model", "frac"])[["bracol_f1", "bracol_acc"]].agg(["mean", "std"]).round(4).to_string())
    C.log("done ->", LOG)


if __name__ == "__main__":
    main()
