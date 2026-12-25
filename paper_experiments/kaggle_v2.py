"""EyeRa v2 experiments on Kaggle. Usage: python kaggle_v2.py A|B|C

A  DR: 3 CNNs + ViT-S x 3 seeds (IDRiD + DDR external), ablations on ConvNeXt-Tiny (preprocessing, size, loss)
B  Glaucoma: 3 CNNs + ViT-S x 3 seeds, 15 epochs (10 SMDG external sources), TTA, Grad-CAM
C  RVO with JSIEC external (4-class and 3-class), multi-source glaucoma training (5 SMDG sources held out)

Every run writes metrics.csv / pred_*.csv / config.json / history.csv; the group zips everything at the end.
"""
import os, sys, glob, zipfile, time, subprocess
sys.stdout.reconfigure(line_buffering=True); sys.stderr.reconfigure(line_buffering=True)
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eyera_exp as E

GROUP = sys.argv[1].upper()
W = "/kaggle/working"
OUT = f"{W}/runs"
CACHE = "/kaggle/tmp/cache"
SEEDS = [0, 1, 2]
N_BOOT = 1000
CNNS = ["resnet50", "efficientnet_b0", "convnext_tiny"]
ALL = CNNS + ["vit_small"]
LOG = f"{W}/train_log_{GROUP}.txt"
dev = torch.device("cuda")
os.makedirs(OUT, exist_ok=True)


def log(s):
    print(s, flush=True)
    open(LOG, "a").write(s + "\n")


def find_input(*names):
    for root, dirs, _ in os.walk("/kaggle/input"):
        for d in dirs:
            if d.lower() in names:
                return os.path.join(root, d)
        if root.count(os.sep) > 6:
            dirs[:] = []
    raise FileNotFoundError(f"Attach one of {names} as notebook input")


def table(name, M):
    rows = []
    for t, df in M.items():
        df.drop(columns=[c for c in ["cpath"] if c in df]).to_csv(f"{W}/manifest_{name}_{t}.csv", index=False)
        for (s, src), g in df.groupby(["split", "source"]):
            rows.append({"task": t, "split": s, "source": src, "n": len(g),
                         **{f"class{i}": int((g.label == i).sum()) for i in range(5)}})
    tb = pd.DataFrame(rows)
    tb.to_csv(f"{W}/dataset_table_{name}.csv", index=False)
    log(tb.to_string())


def run(task, df, backbone, seed, tag_dir, size=384, preprocess="clahe", loss="wce", epochs=15, tta=False):
    out = f"{OUT}/{tag_dir}/{backbone}/seed{seed}"
    if os.path.exists(f"{out}/metrics.csv"):
        return None
    d = E.cache_images(df.drop(columns=[c for c in ["cpath"] if c in df]), CACHE, size, preprocess, workers=4)
    lr = 1e-4 if backbone.startswith("vit") else 3e-4
    cfg = E.Cfg(task=task, backbone=backbone, size=size, preprocess=preprocess, loss=loss, epochs=epochs,
                seed=seed, lr=lr, workers=4, batch=24 if size <= 384 else 12)
    t0 = time.time()
    model = E.train_one(cfg, d, out, dev, log)
    E.evaluate(task, model, d, out, cfg, dev, N_BOOT)
    if tta:
        E.evaluate(task, model, d, out, cfg, dev, N_BOOT, tta=True, tag="_tta")
    log(f"done {tag_dir}/{backbone}/seed{seed} in {(time.time()-t0)/60:.1f} min")
    return model


def keep_ckpt_only(path_glob_keep):
    for p in glob.glob(f"{OUT}/**/best.pt", recursive=True):
        if not any(k in p for k in path_glob_keep):
            os.remove(p)


# ------------------------------------------------------------------ A: DR
if GROUP == "A":
    APTOS = find_input("aptos2019-blindness-detection")
    DDR = find_input("ddrdataset", "ddr-dataset", "ddr")
    IDRID = "/kaggle/tmp/idrid"
    if not os.path.isdir(IDRID):
        from datasets import load_dataset
        ds = load_dataset("amin-nejad/idrid-disease-grading")
        names = ds[next(iter(ds))].features["label"].names
        for split in ds:
            for i, ex in enumerate(ds[split]):
                d = f"{IDRID}/{split}/{names[ex['label']]}"; os.makedirs(d, exist_ok=True)
                ex["image"].save(f"{d}/{split}_{i:04d}.png")
    dr = E.build_dr_manifest(APTOS, IDRID, seed=0)
    ddr = E.build_ddr_test(DDR)
    dr = pd.concat([dr, ddr], ignore_index=True)
    table("A", {"dr": dr})
    assert (dr.split == "test_IDRiD").sum() == 516, "IDRiD not fully loaded"
    for b in ALL:
        for s in SEEDS:
            run("dr", dr, b, s, "dr")
            torch.cuda.empty_cache()
    keep_ckpt_only([])
    # ablations: ConvNeXt-Tiny, one factor changed at a time from the main setting (CLAHE, 384, weighted CE)
    for name, kw in [("prep_none", {"preprocess": "none"}), ("prep_ben", {"preprocess": "ben"}),
                     ("size_224", {"size": 224}), ("size_512", {"size": 512}),
                     ("loss_ce", {"loss": "ce"}), ("loss_focal", {"loss": "focal"})]:
        for s in SEEDS:
            run("dr", dr, "convnext_tiny", s, f"ablation_dr/{name}", **kw)
            torch.cuda.empty_cache()
        keep_ckpt_only([])

# ------------------------------------------------------------------ B: glaucoma
elif GROUP == "B":
    AIROGS = find_input("glaucoma-dataset-eyepacs-airogs-light-v2")
    SMDG = find_input("multichannel-glaucoma-benchmark-dataset")
    gl = E.build_glaucoma_airogs_light(AIROGS, external=E.load_smdg(SMDG), seed=0)
    table("B", {"glaucoma": gl})
    for b in ALL:
        for s in SEEDS:
            run("glaucoma", gl, b, s, "glaucoma", epochs=15, tta=True)
            torch.cuda.empty_cache()
        keep_ckpt_only(["glaucoma/convnext_tiny/seed0"])
    # Grad-CAM: ConvNeXt-Tiny seed 0 on REFUGE1 (transfers) and G1020 (fails)
    ck = f"{OUT}/glaucoma/convnext_tiny/seed0/best.pt"
    m = E.make_model("convnext_tiny", 2).to(dev)
    m.load_state_dict(torch.load(ck, map_location=dev))
    d = E.cache_images(gl, CACHE, 384, "clahe", workers=4)
    rng = np.random.default_rng(0)
    for src in ["REFUGE1", "G1020", "EyePACS-AIROGS-light-v2"]:
        sub = d[(d.source == src) & (d.label == 1) & (d.split.str.startswith("test"))]
        pick = sub.iloc[rng.choice(len(sub), size=min(6, len(sub)), replace=False)]
        E.gradcam_panel(m, [(r.cpath, r.label, src) for r in pick.itertuples()], 384,
                        f"{W}/gradcam_{src}.png", dev,
                        lambda cap, lab, p: f"{cap}  glaucoma  p={p:.2f}")
    log("gradcam done")
    keep_ckpt_only([])

# ------------------------------------------------------------------ C: RVO external + multi-source glaucoma
elif GROUP == "C":
    RFMID = find_input("retinal-disease-classification")
    JSIEC = find_input("fundusimage1000")
    AIROGS = find_input("glaucoma-dataset-eyepacs-airogs-light-v2")
    SMDG = find_input("multichannel-glaucoma-benchmark-dataset")
    RAO = "/kaggle/tmp/rao_mendeley"
    os.makedirs(RAO, exist_ok=True)
    zipfile.ZipFile(os.path.join(HERE, "data", "RFMiD_RAO_v2.zip")).extractall(RAO)
    rvo4 = E.build_rvo_v2(RFMID, RAO, JSIEC, n_classes=4, seed=0)
    rvo3 = E.build_rvo_v2(RFMID, RAO, JSIEC, n_classes=3, seed=0)
    log(f"rvo4 removed as JSIEC duplicates: {rvo4.attrs.get('removed_as_external_duplicates')}, "
        f"rvo3: {rvo3.attrs.get('removed_as_external_duplicates')}")
    E.TASKS["rvo3"] = {"classes": ["Normal", "BRVO", "CRVO"]}
    ms = E.build_glaucoma_multisource(AIROGS, SMDG, seed=0)
    table("C", {"rvo4": rvo4, "rvo3": rvo3, "glaucoma_ms": ms})
    for b in ALL:
        for s in SEEDS:
            run("rvo", rvo4, b, s, "rvo4")
            run("rvo3", rvo3, b, s, "rvo3")
            torch.cuda.empty_cache()
    keep_ckpt_only([])
    for b in ["convnext_tiny", "resnet50"]:
        for s in SEEDS:
            run("glaucoma", ms, b, s, "glaucoma_multisource", epochs=15, tta=True)
            torch.cuda.empty_cache()
        keep_ckpt_only([])

keep_ckpt_only([])
files = [f for pat in ["*.csv", "*.txt", "*.png", "runs/**/metrics*.csv", "runs/**/config.json",
                       "runs/**/history.csv", "runs/**/pred*.csv"]
         for f in glob.glob(f"{W}/{pat}", recursive=True)]
with zipfile.ZipFile(f"{W}/EyeRa_v2_{GROUP}.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, os.path.relpath(f, W))
log(f"ALL DONE {GROUP}: {len(files)} files")
