"""Fine-tuning on Plant Pathology 2020 (apple orchard photographs).

Plant Pathology 2020 has no public test labels, so we hold out 20 % of the labelled
single-disease images per class as a test set (split seed 42) and fine-tune on the rest.
Three settings, each with 10, 25, 50 and 100 % of the training pool, two architectures and
three seeds (54 runs):

  F1  PlantVillage only, orchard images never seen       (zero-shot baseline)
  F2  ImageNet            -> Plant Pathology 2020
  F3  ImageNet -> PlantVillage -> Plant Pathology 2020

Results are appended to logs/runs_pp2020.jsonl; runs already recorded are skipped, so the
script can be stopped and restarted.
"""
import os
import time

import numpy as np
import pandas as pd
import timm
import torch

import common as C

LOG = C.LOGS / "runs_pp2020.jsonl"
CKPT = C.REPO / "checkpoints"
CKPT.mkdir(exist_ok=True)
MODELS = os.environ.get("MODELS", "resnet18,convnext_tiny").split(",")
PP_TO_PV = {"healthy": "Apple___healthy", "rust": "Apple___Cedar_apple_rust", "scab": "Apple___Apple_scab"}


def pp_frame(classes):
    """The labelled single-disease images, mapped onto the PlantVillage apple classes."""
    lab = pd.read_csv(C.PP2020_DIR / "train.csv")
    lab = lab[lab.multiple_diseases == 0]
    rows = []
    for r in lab.itertuples():
        for col, pv in PP_TO_PV.items():
            if getattr(r, col) == 1:
                rows.append((str(C.PP2020_DIR / "images" / f"{r.image_id}.jpg"), classes.index(pv)))
    return pd.DataFrame(rows, columns=["path", "label"])


def stratified_split(labels, seed=C.SPLIT_SEED):
    """20 % per class as a test set; the rest in a fixed order so subsets are nested."""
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
    C.log("device:", C.DEVICE, "| batch", C.BATCH, "| models", MODELS)
    df_pv, classes = C.pv_dataframe()
    pv_test, pv_tr, pv_va = C.pv_split(df_pv)
    pp = pp_frame(classes)
    test_idx, order = stratified_split(pp.label.values)
    allowed = sorted(pp.label.unique())
    C.log(f"PlantVillage {len(df_pv)} images | train {len(pv_tr)} val {len(pv_va)} test {len(pv_test)}")
    C.log(f"Plant Pathology 2020 {len(pp)} images, {len(allowed)} classes | test {len(test_idx)}")

    def subset(frac):
        tr, va = [], []
        for lab, idx in order.items():
            m = max(2, int(round(frac * len(idx))))
            k = max(1, int(round(C.VAL_FRAC * m)))
            tr.extend(idx[: m - k]); va.extend(idx[m - k: m])
        return np.array(sorted(tr)), np.array(sorted(va))

    C.log("caching images ...")
    Xpv_tr = C.cache(df_pv.path.values[pv_tr], "PlantVillage train")
    Xpv_va = C.cache(df_pv.path.values[pv_va], "PlantVillage val")
    Xpv_te = C.cache(df_pv.path.values[pv_test], "PlantVillage test")
    Xpp = C.cache(pp.path.values, "Plant Pathology 2020")
    ypv_tr, ypv_va, ypv_te = (df_pv.label.values[i] for i in (pv_tr, pv_va, pv_test))
    ypp = pp.label.values
    Xpp_te, ypp_te = Xpp[test_idx], ypp[test_idx]
    all_labels = list(range(len(classes)))

    have = C.done_runs(LOG)
    base_states = {}
    for model_name in MODELS:
        for seed in C.SEEDS:
            ck = CKPT / f"plantvillage_{model_name}_s{seed}.pt"
            rid = f"F1_{model_name}_s{seed}"
            if ck.exists():
                base_states[(model_name, seed)] = torch.load(ck, map_location="cpu")
                if rid in have:
                    continue
            t0 = time.time()
            if (model_name, seed) not in base_states:
                C.log(f"training the PlantVillage base model: {model_name}, seed {seed}")
                net, _ = C.train(model_name, len(classes), Xpv_tr, ypv_tr, Xpv_va, ypv_va, seed)
                state = {k: v.cpu() for k, v in net.state_dict().items()}
                torch.save(state, ck)
                base_states[(model_name, seed)] = state
            else:
                net = timm.create_model(model_name, pretrained=False, num_classes=len(classes))
                net.load_state_dict(base_states[(model_name, seed)])
                net = net.to(C.DEVICE).to(memory_format=torch.channels_last)
            pp_s = C.scores(ypp_te, C.predict(net, Xpp_te, allowed), allowed)
            pv_s = C.scores(ypv_te, C.predict(net, Xpv_te), all_labels)
            C.record(LOG, dict(run_id=rid, setting="F1_zeroshot", model=model_name, seed=seed, frac=0.0,
                               n_field_train=0, n_test=int(len(test_idx)), batch=C.BATCH,
                               minutes=(time.time() - t0) / 60,
                               **{f"pp_{k}": v for k, v in pp_s.items()},
                               **{f"pv_{k}": v for k, v in pv_s.items()}))
            C.log(f"  saved {rid}: PP2020 F1 {pp_s['f1']*100:.2f} | PlantVillage F1 {pv_s['f1']*100:.2f}")
            del net; torch.cuda.empty_cache()

    for setting in ["F2_field_only", "F3_pv_then_field"]:
        for model_name in MODELS:
            for frac in C.FRACTIONS:
                for seed in C.SEEDS:
                    rid = f"{setting}_{model_name}_f{frac:.2f}_s{seed}"
                    if rid in have:
                        continue
                    tr_i, va_i = subset(frac)
                    init = base_states.get((model_name, seed)) if setting.startswith("F3") else None
                    if setting.startswith("F3") and init is None:
                        C.log(f"{rid}: no PlantVillage checkpoint, skipped")
                        continue
                    C.log(f"{rid}: {len(tr_i)} train / {len(va_i)} val orchard images")
                    t0 = time.time()
                    net, info = C.train(model_name, len(classes), Xpp[tr_i], ypp[tr_i], Xpp[va_i], ypp[va_i],
                                        seed, init_state=init, val_labels=sorted(np.unique(ypp[va_i])))
                    pp_s = C.scores(ypp_te, C.predict(net, Xpp_te, allowed), allowed)
                    pv_s = C.scores(ypv_te, C.predict(net, Xpv_te), all_labels)
                    C.record(LOG, dict(run_id=rid, setting=setting, model=model_name, seed=seed, frac=frac,
                                       n_field_train=int(len(tr_i)), n_test=int(len(test_idx)), batch=C.BATCH,
                                       minutes=(time.time() - t0) / 60, best_epoch=info["best_epoch"],
                                       **{f"pp_{k}": v for k, v in pp_s.items()},
                                       **{f"pv_{k}": v for k, v in pv_s.items()}))
                    C.log(f"  saved {rid}: PP2020 F1 {pp_s['f1']*100:.2f} | PlantVillage F1 {pv_s['f1']*100:.2f}")
                    del net; torch.cuda.empty_cache()

    R = pd.DataFrame([__import__("json").loads(l) for l in open(LOG)])
    print(R.groupby(["setting", "model", "frac"])[["pp_f1", "pp_acc", "pv_f1"]].agg(["mean", "std"]).round(4).to_string())
    C.log("done ->", LOG)


if __name__ == "__main__":
    main()
