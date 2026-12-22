"""Builds the figures used in paper_final/main.tex from the saved experiment results.

Reads results/csv, results/logs/runs.jsonl and the two ablation checkpoints (A0, A7);
writes PDFs (and PNG previews) to paper_final/figures/.
"""
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path("/Research/Plant")
RES = ROOT / "results"
OUT = ROOT / "paper_final" / "figures"
PV_COLOR = ROOT / "archive(1)" / "plantvillage dataset" / "color"
PLANTDOC = [ROOT / "archive" / "train", ROOT / "archive" / "test"]
PP2020 = ROOT / "plant-pathology-2020-fgvc7"
OUT.mkdir(parents=True, exist_ok=True)

COL_W, TEXT_W = 3.5, 7.16
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
NICE = {"resnet18": "ResNet-18", "resnet50": "ResNet-50", "mobilenetv3_large_100": "MobileNetV3-L",
        "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T", "vit_small_patch16_224": "ViT-S/16"}
ORDER = list(NICE)
COLORS = dict(zip(ORDER, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]))
MARK = dict(zip(ORDER, ["o", "s", "^", "v", "D", "P"]))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=250)
    plt.close(fig)
    print("saved", name)


def load_rgb(path, size=224):
    im = Image.open(path)
    im.draft("RGB", (size * 2, size * 2))
    return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def pretty_cls(c):
    c = c.replace("___", ": ").replace("_", " ").replace(",", "")
    return re.sub(r"\s+", " ", c).strip()


SHORT = {"Corn (maize)": "Corn", "Cherry (including sour)": "Cherry", "Pepper bell": "Pepper",
         "Cercospora leaf spot Gray leaf spot": "Gray leaf spot", "Tomato Yellow Leaf Curl Virus": "Yellow leaf curl",
         "Spider mites Two-spotted spider mite": "Spider mites", "Haunglongbing (Citrus greening)": "Citrus greening",
         "Leaf blight (Isariopsis Leaf Spot)": "Leaf blight", "Esca (Black Measles)": "Esca",
         "Tomato mosaic virus": "Mosaic virus", "Northern Leaf Blight": "N. leaf blight",
         "Septoria leaf spot": "Septoria spot", "Powdery mildew": "Powd. mildew"}


def short_cls(c):
    s = pretty_cls(c)
    for a, b in SHORT.items():
        s = s.replace(a, b)
    return s


runs = [json.loads(l) for l in open(RES / "logs" / "runs.jsonl")]
cross = pd.read_csv(RES / "csv" / "cross_dataset.csv").set_index("model")
eff = pd.read_csv(RES / "csv" / "efficiency.csv").set_index("model")

# ---------------------------------------------------------------- Fig. 1: lab vs field teaser
pv_img = sorted((PV_COLOR / "Apple___Apple_scab").iterdir())[5]
pd_img = sorted((ROOT / "archive" / "test" / "Apple_Scab_Leaf").iterdir())[1]
pp_lab = pd.read_csv(PP2020 / "train.csv")
pp_img = PP2020 / "images" / f"{pp_lab[pp_lab.scab == 1].image_id.iloc[3]}.jpg"

fig = plt.figure(figsize=(COL_W, 2.75))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.06)
for j, (p, t) in enumerate([(pv_img, "PlantVillage (lab)"), (pd_img, "PlantDoc (field/web)"),
                            (pp_img, "Plant Pathology 2020")]):
    ax = fig.add_subplot(gs[0, j]); ax.imshow(load_rgb(p)); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.4)
    ax.set_title(t, fontsize=7, pad=2)
fig.text(0.5, 0.515, "All three images: apple scab", ha="center", fontsize=6.5, style="italic")
ax = fig.add_subplot(gs[1, :])
cols = [("test_f1_mean", "PlantVillage test"), ("PlantDoc_f1_mean", "PlantDoc"),
        ("PlantPath2020_f1_mean", "Plant Pathology 2020")]
x = np.arange(len(cols))
for k, m in enumerate(ORDER):
    ax.scatter(x + (k - 2.5) * 0.09, [cross.loc[m, c] * 100 for c, _ in cols], s=14, marker=MARK[m],
               color=COLORS[m], label=NICE[m], zorder=3, edgecolor="black", linewidth=0.3)
ax.set_xticks(x); ax.set_xticklabels([n for _, n in cols]); ax.set_xlim(-0.5, 2.5)
ax.set_ylim(0, 105); ax.set_ylabel("Macro-F1 (%)")
ax.grid(axis="y", linewidth=0.3, alpha=0.5)
ax.legend(ncol=2, frameon=False, fontsize=5.8, loc="center", bbox_to_anchor=(0.5, 0.66),
          handletextpad=0.2, columnspacing=0.8, labelspacing=0.25)
save(fig, "fig1_lab_vs_field")

# ---------------------------------------------------------------- F1 vs latency
fig, ax = plt.subplots(figsize=(COL_W, 1.9))
for m in ORDER:
    e = eff.loc[NICE[m]]
    ax.scatter(e.latency_ms, cross.loc[m, "test_f1_mean"] * 100, s=e.params_m * 5, color=COLORS[m],
               alpha=0.75, edgecolor="black", linewidth=0.4, zorder=3)
    dx, dy, ha = {"efficientnet_b0": (-0.05, 0.07, "right"), "mobilenetv3_large_100": (0.06, 0.02, "left"),
                  "resnet18": (0.06, 0.05, "left"), "vit_small_patch16_224": (-0.07, 0.03, "right")}.get(m, (0.07, 0.03, "left"))
    ax.text(e.latency_ms + dx, cross.loc[m, "test_f1_mean"] * 100 + dy, NICE[m], fontsize=6.5, ha=ha)
ax.set_xlabel("GPU latency, batch size 1 (ms)"); ax.set_ylabel("Test macro-F1 (%)")
ax.set_xlim(0.6, 2.6); ax.set_ylim(97.7, 99.2); ax.grid(linewidth=0.3, alpha=0.5)
save(fig, "fig_f1_latency")

# ---------------------------------------------------------------- data efficiency
ds = pd.DataFrame([r for r in runs if r["part"] == "DS"])
fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 1.75))
for ax, (c, t) in zip(axes, [("test_f1", "PlantVillage test"), ("PlantDoc_f1", "PlantDoc"),
                             ("PlantPath2020_f1", "Plant Pathology 2020")]):
    for m in ["resnet18", "efficientnet_b0"]:
        g = ds[ds.model == m].groupby("frac")[c].agg(["mean", "std"])
        ax.errorbar(g.index * 100, g["mean"] * 100, yerr=g["std"] * 100, marker=MARK[m], ms=3.5, lw=1.1,
                    capsize=2, color=COLORS[m], label=NICE[m])
    ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 50, 80]); ax.set_xticklabels(["5", "10", "20", "50", "80"])
    ax.minorticks_off(); ax.set_title(t); ax.set_xlabel("Training data (%)"); ax.grid(linewidth=0.3, alpha=0.5)
axes[0].set_ylabel("Macro-F1 (%)"); axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout(w_pad=1.2)
save(fig, "fig_data_efficiency")

# ---------------------------------------------------------------- Grad-CAM (A0 color vs A7 segmented, ResNet-18 seed 0)
classes = sorted(d.name for d in PV_COLOR.iterdir() if d.is_dir() and "___" in d.name)
rows = []
for i, c in enumerate(classes):
    for f in sorted(os.listdir(PV_COLOR / c)):
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            stem = re.sub(r"_final_masked$", "", os.path.splitext(f)[0].lower())
            rows.append((str(PV_COLOR / c / f), i, f"{c}/{stem}"))
df = pd.DataFrame(rows, columns=["path", "label", "key"]).drop_duplicates("key").sort_values("key").reset_index(drop=True)
rng = np.random.RandomState(42)
test_mask = np.zeros(len(df), bool)
for lab in sorted(df.label.unique()):
    idx = np.where(df.label.values == lab)[0]
    perm = rng.permutation(idx)
    test_mask[perm[:int(round(len(perm) * 0.2))]] = True
assert test_mask.sum() == 10858

# PlantDoc images of the mapped classes (the same folder -> class mapping as in the experiments)
pd_map = pd.read_csv(RES / "csv" / "plantdoc_mapping.csv")
pd_map = pd_map[pd_map.pv_class.notna()]
allowed = sorted({classes.index(c) for c in pd_map.pv_class})

pick = np.random.RandomState(7)
pv_sel = [(df.path[i], df.label[i]) for i in pick.choice(np.where(test_mask)[0], 3, replace=False)]
pd_rows = [(str(root / r.folder / f), classes.index(r.pv_class)) for r in pd_map.itertuples() for root in PLANTDOC
           if (root / r.folder).is_dir()
           for f in sorted(os.listdir(root / r.folder)) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
pd_sel = [pd_rows[i] for i in pick.choice(len(pd_rows), 3, replace=False)]
samples = [("PV", p, y) for p, y in pv_sel] + [("PD", p, y) for p, y in pd_sel]

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
raw = np.stack([load_rgb(p) for _, p, _ in samples])
xb = (torch.from_numpy(raw).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD


def gradcam(net, x, mask=None):
    store = {}
    def hook(m, i, o):
        store["a"] = o; o.register_hook(lambda g: store.__setitem__("g", g))
    h = net.layer4.register_forward_hook(hook)
    net.eval(); net.zero_grad()
    out = net(x)
    if mask is not None:
        out = out + mask
    pred = out.argmax(1)
    out.gather(1, pred.view(-1, 1)).sum().backward(); h.remove()
    cam = F.relu((store["g"].mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam - cam.amin((2, 3), keepdim=True); cam = cam / cam.amax((2, 3), keepdim=True).clamp_min(1e-8)
    return cam[:, 0].detach().numpy(), pred.numpy()


# field images are scored like in the experiments: arg-max over the classes present in PlantDoc
mask = torch.zeros(len(samples), len(classes))
for r, (src, _, _) in enumerate(samples):
    if src == "PD":
        mask[r] = -1e4; mask[r, allowed] = 0
cams = {}
for aid in ["A0", "A7"]:
    net = timm.create_model("resnet18", pretrained=False, num_classes=len(classes))
    net.load_state_dict(torch.load(RES / "checkpoints" / f"{aid}_s0.pt", map_location="cpu"))
    cams[aid] = gradcam(net, xb.clone(), mask)

from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
GOOD, BAD = "#1b7f3b", "#c0392b"
cmap = plt.get_cmap("turbo")


def overlay(ax, img, cam):
    ax.imshow(img)
    rgba = cmap(cam)
    rgba[..., 3] = np.clip((cam - 0.12) / 0.88, 0, 1) ** 0.8 * 0.7       # low activations stay transparent
    ax.imshow(rgba)


def badge(ax, text, ok):
    sym = r"$\checkmark$" if ok else r"$\times$"
    ax.text(0.5, -0.04, sym + " " + text, transform=ax.transAxes, ha="center", va="top", fontsize=6.1,
            color="white", bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.3", fc=GOOD if ok else BAD, ec="none"))


W, H = TEXT_W, 2.82                      # inches
img = 1.0                                # image side (in)
x_lab, gap, mid, top_h = 0.34, 0.09, 0.2, 0.5
fig = plt.figure(figsize=(W, H))
axes = np.empty((2, 6), dtype=object)
for r in range(2):
    for j in range(6):
        x = x_lab + j * (img + gap) + (mid if j >= 3 else 0)
        y = H - top_h - (r + 1) * img - r * 0.27
        axes[r, j] = fig.add_axes([x / W, y / H, img / W, img / H])
for j, (src, p, y) in enumerate(samples):
    fig.text((x_lab + j * (img + gap) + (mid if j >= 3 else 0) + img / 2) / W, (H - top_h + 0.1) / H,
             short_cls(classes[y]), ha="center", va="bottom", fontsize=6.4, style="italic")
    for r, aid in enumerate(["A0", "A7"]):
        cam, pr = cams[aid]
        overlay(axes[r, j], raw[j], cam[j])
        badge(axes[r, j], short_cls(classes[pr[j]]), pr[j] == y)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5); sp.set_color("#8a93a0")
for k, (name, col) in enumerate([("PlantVillage test images (lab)", "#3b6ea5"), ("PlantDoc images (field / web)", "#b5651d")]):
    x0 = x_lab + k * (3 * (img + gap) + mid); w = 3 * img + 2 * gap
    fig.patches.append(FancyBboxPatch((x0 / W, (H - 0.24) / H), w / W, 0.2 / H, boxstyle="round,pad=0,rounding_size=0.01",
                                      transform=fig.transFigure, fc=col, ec="none"))
    fig.text((x0 + w / 2) / W, (H - 0.14) / H, name, ha="center", va="center", fontsize=7.4, color="white", fontweight="bold")
for r, n in enumerate(["Trained on color\nimages (A0)", "Trained on segmented\nimages (A7)"]):
    fig.text(0.16 / W, (H - top_h - (r + 0.5) * img - r * 0.27) / H, n, rotation=90, ha="center", va="center", fontsize=6.6)
xcb = x_lab + 6 * (img + gap) + mid + 0.02
cax = fig.add_axes([xcb / W, (H - top_h - 2 * img - 0.27) / H, 0.07 / W, (2 * img + 0.27) / H])
cb = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=cmap), cax=cax)
cb.set_ticks([0, 1]); cb.set_ticklabels(["low", "high"]); cb.ax.tick_params(labelsize=5.5, length=0, pad=1)
cb.outline.set_linewidth(0.4)
fig.savefig(OUT / "fig_gradcam.pdf", bbox_inches=None); fig.savefig(OUT / "fig_gradcam.png", dpi=250, bbox_inches=None)
plt.close(fig); print("saved fig_gradcam")
print("Grad-CAM predictions:", {a: [classes[i] for i in cams[a][1]] for a in cams})
print("true:", [classes[y] for _, _, y in samples])

# ---------------------------------------------------------------- dataset samples (Datasets section)
sample_specs = [
    ("PlantVillage", [PV_COLOR / c for c in ["Tomato___Late_blight", "Corn_(maize)___Common_rust_", "Grape___Black_rot",
                                             "Potato___Early_blight", "Apple___Cedar_apple_rust", "Pepper,_bell___healthy"]]),
    ("PlantDoc", [ROOT / "archive" / "train" / c for c in ["Tomato_leaf_late_blight", "Corn_rust_leaf", "grape_leaf_black_rot",
                                                            "Potato_leaf_early_blight", "Apple_rust_leaf", "Bell_pepper_leaf"]]),
]
titles = ["Tomato late blight", "Corn common rust", "Grape black rot", "Potato early blight", "Apple rust", "Pepper healthy"]
pp_ids = [pp_lab[pp_lab[c] == 1].image_id.iloc[k] for c, k in
          [("healthy", 0), ("healthy", 7), ("rust", 2), ("rust", 9), ("scab", 0), ("scab", 11)]]
pp_titles = ["Healthy", "Healthy", "Rust", "Rust", "Scab", "Scab"]
fig, axes = plt.subplots(3, 6, figsize=(TEXT_W, 3.75), gridspec_kw={"hspace": 0.28, "wspace": 0.05})
for r, (name, dirs) in enumerate(sample_specs):
    for j, d in enumerate(dirs):
        k = 6 if d.name == "Potato_leaf_early_blight" else 3      # index 3 carries a stock-photo watermark
        f = sorted(x for x in d.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png"))[k]
        axes[r, j].imshow(load_rgb(f)); axes[r, j].set_title(titles[j], fontsize=6.5, pad=2)
for j, (i, t) in enumerate(zip(pp_ids, pp_titles)):
    axes[2, j].imshow(load_rgb(PP2020 / "images" / f"{i}.jpg")); axes[2, j].set_title(t, fontsize=6.5, pad=2)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
for r, n in enumerate(["PlantVillage", "PlantDoc", "Plant Path. 2020"]):
    axes[r, 0].set_ylabel(n, fontsize=7)
fig.subplots_adjust(left=0.03, right=0.99, top=0.95, bottom=0.01)
save(fig, "fig_dataset_samples")

# ---------------------------------------------------------------- training curves (convergence of the 15-epoch budget)
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.6))
for m in ORDER:
    H = [r["hist"] for r in runs if r["part"] == "CMP" and r["model"] == m]
    loss = np.array([[h["train_loss"] for h in hh] for hh in H]); f1 = np.array([[h["val_f1"] for h in hh] for hh in H]) * 100
    ep = np.arange(1, loss.shape[1] + 1)
    axes[0].plot(ep, loss.mean(0), color=COLORS[m], lw=1, label=NICE[m])
    axes[1].plot(ep, f1.mean(0), color=COLORS[m], lw=1)
    axes[1].fill_between(ep, f1.mean(0) - f1.std(0), f1.mean(0) + f1.std(0), color=COLORS[m], alpha=0.15, lw=0)
axes[0].set_yscale("log"); axes[0].set_ylabel("Training loss"); axes[1].set_ylabel("Val. macro-F1 (%)")
axes[1].set_ylim(90, 100)
for ax in axes:
    ax.set_xlabel("Epoch"); ax.set_xticks([1, 5, 10, 15]); ax.grid(linewidth=0.3, alpha=0.5)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=5.8,
           bbox_to_anchor=(0.53, 1.13), handlelength=1.4, columnspacing=0.8)
fig.tight_layout(w_pad=0.8)
save(fig, "fig_training_curves")

# ---------------------------------------------------------------- ablation deltas
abl = pd.DataFrame([r for r in runs if r["part"] == "ABL"])
metrics = [("pv_color_f1", "PV-color"), ("pv_segmented_f1", "PV-segm."), ("PlantDoc_f1", "PlantDoc"),
           ("PlantPath2020_f1", "Plant Path. 2020")]
mean = abl.groupby("ablation")[[c for c, _ in metrics]].mean() * 100
std = abl.groupby("ablation")[[c for c, _ in metrics]].std() * 100
ids = [f"A{i}" for i in range(1, 10)]
fig, ax = plt.subplots(figsize=(COL_W, 1.85))
w = 0.2
for k, ((c, n), col) in enumerate(zip(metrics, ["#4c72b0", "#8172b2", "#dd8452", "#55a868"])):
    ax.bar(np.arange(len(ids)) + (k - 1.5) * w, mean.loc[ids, c] - mean.loc["A0", c], w, yerr=std.loc[ids, c],
           capsize=1.5, color=col, label=n, edgecolor="black", linewidth=0.3, error_kw={"lw": 0.6})
ax.axhline(0, color="black", lw=0.6)
names = {"A1": "No pre-train", "A2": "Frozen", "A3": "No aug.", "A4": "Flip only", "A5": "Flip+rot.",
         "A6": "Strong aug.", "A7": "Segmented", "A8": "128 px", "A9": "Label smooth."}
ax.set_xticks(np.arange(len(ids))); ax.set_xticklabels(ids)
ax.set_ylabel(r"$\Delta$ macro-F1 vs. A0"); ax.grid(axis="y", linewidth=0.3, alpha=0.5)
ax.set_ylim(-72, 24)
ax.legend(ncol=2, frameon=False, loc="lower right", fontsize=6)
save(fig, "fig_ablation_delta")

# ---------------------------------------------------------------- confusion matrix of the best model (ConvNeXt-T, seed 0)
z = np.load(RES / "preds" / "CMP_convnext_tiny_s0.npz")
cm = np.zeros((len(classes), len(classes)))
np.add.at(cm, (z["y"], z["pred"]), 1)
cmn = cm / cm.sum(1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(COL_W, 3.3))
im = ax.imshow(np.where(cmn > 0, cmn, np.nan), cmap="viridis", norm=matplotlib.colors.LogNorm(0.3, 100))
ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
ax.set_xticklabels(range(1, len(classes) + 1), fontsize=4.2, rotation=90)
ax.set_yticklabels([f"{short_cls(c)} ({i + 1})" for i, c in enumerate(classes)], fontsize=4.2)
ax.set_xlabel("Predicted class ID"); ax.set_ylabel("True class")
for a, b in [(classes.index("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"), classes.index("Corn_(maize)___Northern_Leaf_Blight")),
             (classes.index("Tomato___Target_Spot"), classes.index("Tomato___Spider_mites Two-spotted_spider_mite"))]:
    ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, edgecolor="red", lw=0.8))
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=5); cb.set_label("Row %", fontsize=6)
ax.spines[:].set_visible(True)
save(fig, "fig_confusion")
print("cm check", cm[classes.index("Tomato___Target_Spot"), classes.index("Tomato___Spider_mites Two-spotted_spider_mite")])
