"""Builds all figures: efficiency-vs-accuracy Pareto plot, pooled confusion
matrix heatmaps (all 3 datasets), and Grad-CAM visualizations (all 3 datasets,
using the saved resnet50_se_cw fold-0 checkpoints)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_plos as C

LOGS = HERE / "logs"
CSV_DIR = HERE / "csv"
FIG_DIR = HERE / "figures"; FIG_DIR.mkdir(exist_ok=True)

LABEL = {"resnet50_base": "ResNet50", "resnet50_se": "ResNet50+SE", "resnet50_cw": "ResNet50+CW",
         "resnet50_se_cw": "ResNet50+SE+CW", "mobilenetv3_large_100": "MobileNetV3-L",
         "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T",
         "vit_small_patch16_224": "ViT-S/16"}
DATASETS = ["plantvillage15", "corn4", "mango8"]
DS_LABEL = {"plantvillage15": "PlantVillage-15", "corn4": "Corn/Maize", "mango8": "Mango"}

# ----------------------------------------------------------- 1. Pareto plot --
import pandas as pd

eff = pd.DataFrame(json.loads(l) for l in open(LOGS / "efficiency.jsonl"))
summary = pd.read_csv(CSV_DIR / "summary_mean_std.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, ds in zip(axes, DATASETS):
    eff_ds = eff[eff.dataset == ds].set_index("variant")
    for cond in LABEL:
        row = summary[(summary.dataset == ds) & (summary.condition == cond)]
        if len(row) == 0:
            continue
        variant = cond if cond not in ("resnet50_cw", "resnet50_se_cw") else \
            ("resnet50_base" if cond == "resnet50_cw" else "resnet50_se")
        if variant not in eff_ds.index:
            continue
        lat = eff_ds.loc[variant, "latency_ms"]
        f1 = row.f1_mean.values[0] * 100
        std = row.f1_std.values[0] * 100
        marker = "o" if "resnet50" in cond else ("^" if cond in ("convnext_tiny", "vit_small_patch16_224") else "s")
        ax.errorbar(lat, f1, yerr=std, marker=marker, markersize=9, capsize=3, label=LABEL[cond])
    ax.set_xlabel("Inference latency (ms/image, batch=1)")
    ax.set_ylabel("Test macro-F1 (%)")
    ax.set_title(DS_LABEL[ds])
    ax.grid(alpha=0.3)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.02), fontsize=9)
fig.suptitle("Accuracy vs. inference latency across 8 architectures (5-fold CV mean ± std)")
fig.tight_layout(rect=[0, 0.14, 1, 1])
fig.savefig(FIG_DIR / "pareto_efficiency.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG_DIR / "pareto_efficiency.pdf", bbox_inches="tight")
plt.close(fig)
print("wrote pareto_efficiency.{png,pdf}")

# ------------------------------------------------- 2. confusion matrix heatmaps --
CLASS_NAMES = {}
for ds in DATASETS:
    _, _, classes = C.list_dataset(C.DATASETS[ds])
    CLASS_NAMES[ds] = classes

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, ds in zip(axes, DATASETS):
    cm = np.load(CSV_DIR / f"confusion_{ds}.npy")
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    labels = CLASS_NAMES[ds]
    short = [l if len(l) < 14 else l[:12] + "…" for l in labels]
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(short, rotation=90, fontsize=6)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(short, fontsize=6)
    ax.set_title(f"{DS_LABEL[ds]} (pooled 5-fold, ResNet50+SE+CW)", fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.tight_layout()
fig.savefig(FIG_DIR / "confusion_matrices_all3.png", dpi=300)
fig.savefig(FIG_DIR / "confusion_matrices_all3.pdf")
plt.close(fig)
print("wrote confusion_matrices_all3.{png,pdf}")

# --------------------------------------------------------------- 3. Grad-CAM --
MODEL_DIR = LOGS / "models"


def gradcam_for_dataset(ds, n_examples=4):
    root = C.DATASETS[ds]
    paths, labels, classes = C.list_dataset(root)
    paths, labels, _ = C.dedup_exact(paths, labels)
    fold_of = C.make_folds(labels, n_folds=C.N_FOLDS, seed=C.SPLIT_SEED)
    test_idx = np.where(fold_of == 0)[0]

    net = C.ResNet50SE(len(classes), pretrained=False, use_se=True).to(C.DEVICE)
    sd = torch.load(MODEL_DIR / f"{ds}_resnet50_se_cw_fold0.pt", map_location=C.DEVICE)
    net.load_state_dict(sd)
    net.eval()

    rng = np.random.RandomState(0)
    chosen = rng.choice(test_idx, size=min(n_examples, len(test_idx)), replace=False)
    imgs = C.cache_images([paths[i] for i in chosen], f"gradcam-{ds}")
    x = C.prep(imgs, False).to(C.DEVICE)
    x.requires_grad_(False)

    acts, grads = {}, {}

    def fwd_hook(m, i, o):
        acts["v"] = o

    def bwd_hook(m, gi, go):
        grads["v"] = go[0]
        return None

    h1 = net.backbone.layer4.register_forward_hook(fwd_hook)
    h2 = net.backbone.layer4.register_full_backward_hook(bwd_hook)

    with torch.autocast("cuda", dtype=C.AMP_DTYPE, enabled=C.DEVICE.type == "cuda"):
        out = net(x)
    pred = out.argmax(1)
    net.zero_grad()
    score = out.gather(1, pred.view(-1, 1)).sum()
    score.backward()
    h1.remove(); h2.remove()

    a = acts["v"].float(); g = grads["v"].float()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1))
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    cam_up = F.interpolate(cam.unsqueeze(1), size=(C.IMG_SIZE, C.IMG_SIZE), mode="bilinear",
                           align_corners=False).squeeze(1).detach().cpu().numpy()

    fig, axs = plt.subplots(2, len(chosen), figsize=(3.2 * len(chosen), 6.4))
    for j in range(len(chosen)):
        img = imgs[j].permute(1, 2, 0).numpy()
        true_c = classes[labels[chosen[j]]]
        pred_c = classes[pred[j].item()]
        ok = "✓" if true_c == pred_c else "✗"
        axs[0, j].imshow(img); axs[0, j].axis("off")
        axs[0, j].set_title(f"{ok} true={true_c[:16]}\npred={pred_c[:16]}", fontsize=7)
        axs[1, j].imshow(img); axs[1, j].imshow(cam_up[j], cmap="jet", alpha=0.45)
        axs[1, j].axis("off")
    fig.suptitle(f"Grad-CAM, ResNet50+SE+CW, {DS_LABEL[ds]} (fold-0 test examples)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"gradcam_{ds}.png", dpi=300)
    fig.savefig(FIG_DIR / f"gradcam_{ds}.pdf")
    plt.close(fig)
    print(f"wrote gradcam_{ds}.{{png,pdf}}")
    del net
    torch.cuda.empty_cache()


for ds in DATASETS:
    gradcam_for_dataset(ds)

print("\nall figures written to", FIG_DIR)

# ----------------------------------------------- 4. Ablation bar chart (PV15) --
abl_order = [("resnet50_base", "Baseline"), ("A1_no_pretrain", "No\npretrain"),
             ("A2_frozen_backbone", "Frozen\nbackbone"), ("A3_no_aug", "No\naug"),
             ("A4_flip_only", "Flip\nonly"), ("A5_flip_rot", "Flip+\nrot"),
             ("A6_strong_aug", "Strong\naug"), ("A8_res128", "Res\n128px"),
             ("A9_label_smooth", "Label\nsmooth")]
summary = pd.read_csv(CSV_DIR / "summary_mean_std.csv")
vals, errs, names = [], [], []
for cond, label in abl_order:
    row = summary[(summary.dataset == "plantvillage15") & (summary.condition == cond)]
    vals.append(row.f1_mean.values[0] * 100); errs.append(row.f1_std.values[0] * 100); names.append(label)
fig, ax = plt.subplots(figsize=(9, 4.5))
colors = ["#444444"] + ["#4C72B0"] * (len(vals) - 1)
ax.bar(range(len(vals)), vals, yerr=errs, capsize=4, color=colors)
ax.axhline(vals[0], color="red", linestyle="--", linewidth=1, label="Baseline")
ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel("Test macro-F1 (%)")
ax.set_ylim(60, 101)
ax.set_title("8-factor ablation study, PlantVillage-15 (5-fold CV mean ± std)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "ablation_bars.png", dpi=300)
fig.savefig(FIG_DIR / "ablation_bars.pdf")
plt.close(fig)
print("wrote ablation_bars.{png,pdf}")

# Separate inset-free zoomed version excluding the frozen-backbone outlier, so the
# small differences among the other 8 configurations remain visible
fig, ax = plt.subplots(figsize=(9, 4.5))
keep = [i for i, (c, _) in enumerate(abl_order) if c != "A2_frozen_backbone"]
ax.bar(range(len(keep)), [vals[i] for i in keep], yerr=[errs[i] for i in keep], capsize=4,
       color=["#444444"] + ["#4C72B0"] * (len(keep) - 1))
ax.axhline(vals[0], color="red", linestyle="--", linewidth=1, label="Baseline")
ax.set_xticks(range(len(keep))); ax.set_xticklabels([names[i] for i in keep], fontsize=8)
ax.set_ylabel("Test macro-F1 (%)")
ax.set_ylim(96, 100)
ax.set_title("Ablation study (zoomed, frozen-backbone outlier excluded)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "ablation_bars_zoom.png", dpi=300)
fig.savefig(FIG_DIR / "ablation_bars_zoom.pdf")
plt.close(fig)
print("wrote ablation_bars_zoom.{png,pdf}")

# --------------------------------------------- 5. Reliability diagrams, all 3 --
def reliability(true, pred, conf, n_bins=10):
    correct = (true == pred).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    centers, accs, counts = [], [], []
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        centers.append(conf[m].mean()); accs.append(correct[m].mean()); counts.append(m.sum())
    return np.array(centers), np.array(accs), np.array(counts)


def load_pooled(dataset, cond):
    trues, preds, confs = [], [], []
    for k in range(5):
        d = np.load(LOGS / "preds" / f"{dataset}__{cond}__fold{k}.npz")
        trues.append(d["true"]); preds.append(d["pred"]); confs.append(d["conf"])
    return np.concatenate(trues), np.concatenate(preds), np.concatenate(confs)


fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
for ax, ds in zip(axes, DATASETS):
    true, pred, conf = load_pooled(ds, "resnet50_se_cw")
    c, a, n = reliability(true, pred, conf)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax.plot(c, a, "o-", color="#C44E52", label="ResNet50+SE+CW")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted confidence"); ax.set_ylabel("Empirical accuracy")
    ax.set_title(DS_LABEL[ds]); ax.legend(fontsize=8)
fig.suptitle("Reliability diagrams, all three datasets (ResNet50+SE+CW, pooled 5-fold)")
fig.tight_layout()
fig.savefig(FIG_DIR / "reliability_all3.png", dpi=300)
fig.savefig(FIG_DIR / "reliability_all3.pdf")
plt.close(fig)
print("wrote reliability_all3.{png,pdf}")
