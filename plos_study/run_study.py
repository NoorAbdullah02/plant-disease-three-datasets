"""PLOS resubmission study: runs stratified 5-fold CV for

  - the main benchmark + proposed improvements, 6 model variants
    (resnet50_base, resnet50_se, resnet50_cw, resnet50_se_cw,
     convnext_tiny, vit_small_patch16_224) on all three datasets, and
  - an 8-factor ablation study on PlantVillage only (resnet50_base plus
    one changed factor each), replacing the single-fixed-split ablation
    from the earlier (rejected) submission.

Every run is logged as one JSON line to logs/runs.jsonl, keyed by a run_id,
so the script can be stopped and restarted without redoing finished runs.
"""
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_plos as C

LOG_FILE = C.LOGS / "runs.jsonl"
PRED_DIR = C.LOGS / "preds"
PRED_DIR.mkdir(exist_ok=True)
MODEL_DIR = C.LOGS / "models"
MODEL_DIR.mkdir(exist_ok=True)

MAIN_VARIANTS = [
    ("resnet50_base", "resnet50_base", dict()),
    ("resnet50_se", "resnet50_se", dict()),
    ("resnet50_cw", "resnet50_base", dict(class_weighted=True)),
    ("resnet50_se_cw", "resnet50_se", dict(class_weighted=True)),
    ("mobilenetv3_large_100", "mobilenetv3_large_100", dict()),
    ("efficientnet_b0", "efficientnet_b0", dict()),
    ("convnext_tiny", "convnext_tiny", dict()),
    ("vit_small_patch16_224", "vit_small_patch16_224", dict()),
]

ABLATIONS = [
    ("A1_no_pretrain", "resnet50_nopre", dict()),
    ("A2_frozen_backbone", "resnet50_frozen", dict()),
    ("A3_no_aug", "resnet50_base", dict(aug="none")),
    ("A4_flip_only", "resnet50_base", dict(aug="flip")),
    ("A5_flip_rot", "resnet50_base", dict(aug="flip_rot")),
    ("A6_strong_aug", "resnet50_base", dict(aug="strong")),
    ("A8_res128", "resnet50_base", dict(img_size=128)),
    ("A9_label_smooth", "resnet50_base", dict(label_smoothing=0.1)),
]


import json

EFF_FILE = C.LOGS / "efficiency.jsonl"
_eff_done = set()
if EFF_FILE.exists():
    for _l in open(EFF_FILE):
        _r = json.loads(_l)
        _eff_done.add((_r["variant"], _r["dataset"]))


def maybe_measure_efficiency(net, variant, dataset):
    key = (variant, dataset)
    if key in _eff_done:
        return
    _eff_done.add(key)
    n_params = C.count_params(net)
    lat = C.measure_latency(net, size=C.IMG_SIZE)
    C.record(EFF_FILE, dict(variant=variant, dataset=dataset, n_params=n_params, latency_ms=round(lat, 3)))
    C.log(f"  efficiency[{variant}]: {n_params / 1e6:.2f}M params, {lat:.2f} ms/image")


def run_one(run_id, variant, kwargs, Xtr, ytr, Xva, yva, Xte, yte, n_classes, seed, dataset, cond_name, fold):
    t0 = time.time()
    net, info = C.train(variant, n_classes, Xtr, ytr, Xva, yva, seed=seed, **kwargs)
    img_size = kwargs.get("img_size", C.IMG_SIZE)
    pred, conf = C.predict_proba(net, Xte, size=img_size)
    sc = C.scores(yte, pred, labels=list(range(n_classes)))
    rec = dict(run_id=run_id, dataset=dataset, condition=cond_name, variant=variant,
               fold=fold, seed=seed, n_classes=n_classes, n_train=len(ytr), n_val=len(yva),
               n_test=len(yte), kwargs={k: v for k, v in kwargs.items()},
               best_epoch=info["best_epoch"], best_val_f1=info["best_val_f1"],
               test_acc=sc["acc"], test_f1=sc["f1"], test_prec=sc["prec"], test_rec=sc["rec"],
               seconds=round(time.time() - t0, 1))
    C.record(LOG_FILE, rec)
    np.savez_compressed(PRED_DIR / f"{run_id}.npz", pred=pred, true=yte, conf=conf)
    if fold == 0 and cond_name in {"resnet50_se_cw", "resnet50_se", "resnet50_base", "resnet50_cw",
                                    "mobilenetv3_large_100", "efficientnet_b0",
                                    "convnext_tiny", "vit_small_patch16_224"}:
        maybe_measure_efficiency(net, variant, dataset)
    if cond_name == "resnet50_se_cw" and fold == 0:
        torch.save(net.state_dict(), MODEL_DIR / f"{dataset}_resnet50_se_cw_fold0.pt")
    del net
    torch.cuda.empty_cache()
    C.log(f"  done {run_id}: test_f1={sc['f1']:.4f} test_acc={sc['acc']:.4f} ({rec['seconds']:.0f}s)")


def main():
    done = C.done_runs(LOG_FILE)
    for ds_name, root in C.DATASETS.items():
        C.log(f"=== dataset {ds_name} ({root}) ===")
        paths, labels, classes = C.list_dataset(root)
        paths, labels, n_dup = C.dedup_exact(paths, labels)
        C.log(f"  {len(paths)} images after removing {n_dup} exact duplicates, {len(classes)} classes")
        X = C.cache_images(paths, ds_name)
        fold_of = C.make_folds(labels, n_folds=C.N_FOLDS, seed=C.SPLIT_SEED)

        conditions = list(MAIN_VARIANTS)
        if ds_name == "plantvillage15":
            conditions += ABLATIONS

        for cond_name, variant, kwargs in conditions:
            for fold in range(C.N_FOLDS):
                run_id = f"{ds_name}__{cond_name}__fold{fold}"
                if run_id in done:
                    continue
                test_idx = np.where(fold_of == fold)[0]
                pool_idx = np.where(fold_of != fold)[0]
                train_idx, val_idx = C.train_val_from_pool(labels, pool_idx, seed=C.SPLIT_SEED + fold)
                Xtr, ytr = X[train_idx], labels[train_idx]
                Xva, yva = X[val_idx], labels[val_idx]
                Xte, yte = X[test_idx], labels[test_idx]
                C.log(f"-> {run_id}  n_train={len(ytr)} n_val={len(yva)} n_test={len(yte)}")
                try:
                    run_one(run_id, variant, kwargs, Xtr, ytr, Xva, yva, Xte, yte,
                            len(classes), seed=fold, dataset=ds_name, cond_name=cond_name, fold=fold)
                except torch.cuda.OutOfMemoryError:
                    C.log(f"  OOM on {run_id}, skipping this run (lower BATCH env var and restart to retry)")
                    torch.cuda.empty_cache()
                except Exception:
                    C.log(f"  ERROR on {run_id}:\n{traceback.format_exc()}")
        del X
        torch.cuda.empty_cache()
    C.log("=== all done ===")


if __name__ == "__main__":
    main()
