"""Builds a PlantDoc-free result package: CSVs, LaTeX tables and figures."""
import json, os, re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

ROOT = Path("/Research/Plant"); OUT = ROOT / "results_nopd"
(OUT/"csv").mkdir(parents=True, exist_ok=True); (OUT/"tables").mkdir(exist_ok=True); (OUT/"figures").mkdir(exist_ok=True)
COL_W, TEXT_W = 3.5, 7.16
plt.rcParams.update({"font.family":"serif","font.serif":["Nimbus Roman","Times New Roman","DejaVu Serif"],
 "mathtext.fontset":"stix","font.size":8,"axes.titlesize":8,"axes.labelsize":8,"legend.fontsize":6.5,
 "xtick.labelsize":6.5,"ytick.labelsize":7,"axes.spines.top":False,"axes.spines.right":False,
 "axes.linewidth":0.6,"pdf.fonttype":42,"ps.fonttype":42,"savefig.bbox":"tight","savefig.pad_inches":0.02})
NICE={"resnet18":"ResNet-18","resnet50":"ResNet-50","mobilenetv3_large_100":"MobileNetV3-L",
      "efficientnet_b0":"EfficientNet-B0","convnext_tiny":"ConvNeXt-T","vit_small_patch16_224":"ViT-S/16"}
ORDER=list(NICE)
M=pd.DataFrame([json.loads(l) for l in open(ROOT/"results/logs/runs.jsonl")])
E=pd.DataFrame([json.loads(l) for l in open(ROOT/"results_field/runs_ablation_ext.jsonl")])
P=pd.DataFrame([json.loads(l) for l in open(ROOT/"results_field/runs_pp2020.jsonl")])
B=pd.DataFrame([json.loads(l) for l in open(ROOT/"results_field/runs_bracol.jsonl")])

def pm(m,s): return f"{m*100:.2f}$\\pm${s*100:.2f}"

# ---------------- 1. architecture comparison (PlantVillage) + cross-dataset on PP2020
C=M[M.part=="CMP"]
rows=[]
for m in ORDER:
    s=C[C.model==m]
    rows.append(dict(model=NICE[m],
        pv_acc=s.test_acc.mean()*100, pv_acc_std=s.test_acc.std()*100,
        pv_prec=s.test_prec.mean()*100, pv_rec=s.test_rec.mean()*100,
        pv_f1=s.test_f1.mean()*100, pv_f1_std=s.test_f1.std()*100,
        pp_acc=s.PlantPath2020_acc.mean()*100, pp_acc_std=s.PlantPath2020_acc.std()*100,
        pp_f1=s.PlantPath2020_f1.mean()*100, pp_f1_std=s.PlantPath2020_f1.std()*100))
arch=pd.DataFrame(rows).round(2); arch.to_csv(OUT/"csv/architectures_pv_and_pp2020.csv", index=False)

# ---------------- 2. ablation on two architectures (PV-color, PV-segm, PP2020)
A=M[M.part=="ABL"]; CVX=E[E.tag=="convnext"]; LONG=E[E.tag=="long"]
abl=[]
for aid in sorted(A.ablation.unique()):
    r=A[A.ablation==aid]; c=CVX[CVX.ablation==aid]
    abl.append(dict(ablation=aid, setting=r.name.iloc[0],
        r18_pv=r.pv_color_f1.mean()*100, r18_pv_std=r.pv_color_f1.std()*100,
        r18_seg=r.pv_segmented_f1.mean()*100, r18_pp=r.PlantPath2020_f1.mean()*100,
        cvx_pv=c.pv_color_f1.mean()*100, cvx_pv_std=c.pv_color_f1.std()*100,
        cvx_seg=c.pv_segmented_f1.mean()*100, cvx_pp=c.PlantPath2020_f1.mean()*100))
abl=pd.DataFrame(abl).round(2); abl.to_csv(OUT/"csv/ablation_two_architectures.csv", index=False)
lng=[]
for aid in ["A0","A1"]:
    s15=A[A.ablation==aid]; s30=LONG[LONG.ablation==aid]
    lng.append(dict(ablation=aid, epochs15=s15.pv_color_f1.mean()*100, epochs30=s30.pv_color_f1.mean()*100,
                    best_epochs_30=list(s30.best_epoch)))
pd.DataFrame(lng).round(2).to_csv(OUT/"csv/ablation_long_schedule.csv", index=False)

# ---------------- 3. training-set size (PV + PP2020)
D=M[M.part=="DS"]
ds=D.groupby(["model","frac"]).agg(n=("n_train","first"), pv=("test_f1","mean"), pv_std=("test_f1","std"),
    pp=("PlantPath2020_f1","mean"), pp_std=("PlantPath2020_f1","std")).reset_index()
for c in ["pv","pv_std","pp","pp_std"]: ds[c]=(ds[c]*100).round(2)
ds["model"]=ds.model.map(NICE); ds.to_csv(OUT/"csv/training_set_size.csv", index=False)

# ---------------- 4. fine-tuning on Plant Pathology 2020 and BRACOL
pp=P.groupby(["model","setting","n_field_train"]).agg(f1=("pp_f1","mean"), f1_std=("pp_f1","std"),
    acc=("pp_acc","mean"), pv_after=("pv_f1","mean")).reset_index()
for c in ["f1","f1_std","acc","pv_after"]: pp[c]=(pp[c]*100).round(2)
pp["model"]=pp.model.map(NICE); pp.to_csv(OUT/"csv/finetune_pp2020.csv", index=False)
br=B.groupby(["model","setting","n_train"]).agg(f1=("bracol_f1","mean"), f1_std=("bracol_f1","std"),
    acc=("bracol_acc","mean"), acc_std=("bracol_acc","std")).reset_index()
for c in ["f1","f1_std","acc","acc_std"]: br[c]=(br[c]*100).round(2)
br["model"]=br.model.map(NICE); br.to_csv(OUT/"csv/finetune_bracol_coffee.csv", index=False)

# ---------------- 5. cross-validation, efficiency, mcnemar, per-class (unchanged, PV only)
for src,dst in [("cv","cross_validation"),("efficiency","efficiency"),("mcnemar","mcnemar_tests"),
                ("per_class_best","per_class_plantvillage"),("pretrained_weights","pretrained_weights"),
                ("class_distribution","plantvillage_class_sizes")]:
    pd.read_csv(ROOT/f"results/csv/{src}.csv").to_csv(OUT/f"csv/{dst}.csv", index=False)
print("CSV tables written:", len(list((OUT/'csv').glob('*.csv'))))

# ================= FIGURES =================
from PIL import Image
import torch, timm, torch.nn.functional as F
PV_COLOR=ROOT/"archive(1)"/"plantvillage dataset"/"color"; PV_SEG=ROOT/"archive(1)"/"plantvillage dataset"/"segmented"
PP2020=ROOT/"plant-pathology-2020-fgvc7"; BRACOL=ROOT/"bracol/coffee-datasets/coffee-datasets/leaf"
COLORS=dict(zip(ORDER,["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b"]))
MARK=dict(zip(ORDER,["o","s","^","v","D","P"]))
def load_rgb(p,size=224):
    im=Image.open(p); im.draft("RGB",(size*2,size*2))
    return np.asarray(im.convert("RGB").resize((size,size),Image.BILINEAR),np.uint8)
def save(fig,n):
    fig.savefig(OUT/f"figures/{n}.pdf"); fig.savefig(OUT/f"figures/{n}.png",dpi=250); plt.close(fig); print("fig:",n)

# --- dataset samples: PV / PP2020 / BRACOL
labpp=pd.read_csv(PP2020/"train.csv")
bl=pd.read_csv(BRACOL/"dataset.csv")
have={int(f.split('.')[0]) for f in os.listdir(BRACOL/"images") if f.endswith('.jpg')}
bl=bl[bl.id.isin(have)&(bl.predominant_stress<5)]
BR_NAMES=["healthy","leaf miner","rust","phoma","cercospora"]
fig,axes=plt.subplots(3,5,figsize=(TEXT_W*0.8,3.6),gridspec_kw={"hspace":0.3,"wspace":0.05})
pv_cls=["Apple___Apple_scab","Corn_(maize)___Common_rust_","Grape___Black_rot","Tomato___Late_blight","Potato___healthy"]
for j,c in enumerate(pv_cls):
    f=sorted(os.listdir(PV_COLOR/c))[4]; axes[0,j].imshow(load_rgb(PV_COLOR/c/f))
    axes[0,j].set_title(c.replace("___",": ").replace("_"," ")[:22],fontsize=5.8,pad=2)
pp_sel=[("healthy",0),("healthy",5),("rust",1),("rust",8),("scab",2)]
for j,(c,k) in enumerate(pp_sel):
    i=labpp[labpp[c]==1].image_id.iloc[k]; axes[1,j].imshow(load_rgb(PP2020/"images"/f"{i}.jpg"))
    axes[1,j].set_title(c,fontsize=5.8,pad=2)
for j in range(5):
    sub=bl[bl.predominant_stress==j]
    if len(sub):
        axes[2,j].imshow(load_rgb(BRACOL/"images"/f"{int(sub.id.iloc[3])}.jpg"))
        axes[2,j].set_title(BR_NAMES[j],fontsize=5.8,pad=2)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
for r,n in enumerate(["PlantVillage\n(lab)","Plant Path. 2020\n(orchard)","BRACOL\n(coffee)"]):
    axes[r,0].set_ylabel(n,fontsize=6.5)
save(fig,"dataset_samples")

# --- training-set size: PV and PP2020
fig,axes=plt.subplots(1,2,figsize=(COL_W,1.8))
for ax,(col,t) in zip(axes,[("test_f1","PlantVillage test"),("PlantPath2020_f1","Plant Pathology 2020")]):
    for m in ["resnet18","efficientnet_b0"]:
        g=D[D.model==m].groupby("frac")[col].agg(["mean","std"])
        ax.errorbar(g.index*100,g["mean"]*100,yerr=g["std"]*100,marker=MARK[m],ms=3.5,lw=1.1,capsize=2,
                    color=COLORS[m],label=NICE[m])
    ax.set_xscale("log"); ax.set_xticks([5,10,20,50,80]); ax.set_xticklabels(["5","10","20","50","80"],fontsize=6.5)
    ax.minorticks_off(); ax.set_title(t,fontsize=7.5); ax.set_xlabel("training data (%)"); ax.grid(linewidth=0.3,alpha=0.5)
axes[0].set_ylabel("Macro-F1 (%)"); axes[0].legend(frameon=False,loc="lower right",fontsize=6)
fig.tight_layout(w_pad=0.8); save(fig,"training_set_size")

# --- ablation deltas, two architectures
fig,axes=plt.subplots(1,2,figsize=(TEXT_W*0.9,2.0),sharey=True)
ids=[f"A{i}" for i in range(1,10)]
for ax,(df,t) in zip(axes,[(A,"ResNet-18"),(CVX,"ConvNeXt-T")]):
    base={c:df[df.ablation=="A0"][c].mean()*100 for c in ["pv_color_f1","pv_segmented_f1","PlantPath2020_f1"]}
    w=0.26
    for k,(c,lbl,col) in enumerate([("pv_color_f1","PV-color","#4c72b0"),("pv_segmented_f1","PV-segm.","#8172b2"),
                                    ("PlantPath2020_f1","Plant Path. 2020","#55a868")]):
        vals=[df[df.ablation==a][c].mean()*100-base[c] for a in ids]
        errs=[df[df.ablation==a][c].std()*100 for a in ids]
        ax.bar(np.arange(9)+(k-1)*w,vals,w,yerr=errs,capsize=1.5,color=col,label=lbl,edgecolor="black",
               linewidth=0.3,error_kw={"lw":0.6})
    ax.axhline(0,color="black",lw=0.6); ax.set_xticks(range(9)); ax.set_xticklabels(ids,fontsize=6.5)
    ax.set_title(t,fontsize=8); ax.grid(axis="y",linewidth=0.3,alpha=0.5)
axes[0].set_ylabel(r"$\Delta$ macro-F1 vs. A0"); axes[1].legend(frameon=False,ncol=3,fontsize=6,loc="lower center")
fig.tight_layout(w_pad=0.8); save(fig,"ablation_deltas_two_architectures")
