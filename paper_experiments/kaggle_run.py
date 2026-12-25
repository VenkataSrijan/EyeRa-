"""EyeRa: remaining runs on Kaggle (glaucoma EfficientNet-B0 / ConvNeXt-Tiny, all RVO runs) + CPU latency.

Same code, data and settings as the Colab run (EyeRa_experiments.ipynb):
size 384, CLAHE, AdamW, weighted CE, 3 seeds; glaucoma 6 epochs, RVO 15 epochs.
Writes /kaggle/working/EyeRa_results_kaggle.zip.
"""
import os, sys, glob, shutil, zipfile, dataclasses, time
import pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eyera_exp as E

OUT = "/kaggle/working/runs/main"
CACHE = "/kaggle/tmp/cache"
SEEDS = [0, 1, 2]
SIZE, PREPROCESS, N_BOOT = 384, "clahe", 1000
os.makedirs(OUT, exist_ok=True)
LOG = "/kaggle/working/train_log_kaggle.txt"


def log(s):
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")


def find_input(*names):
    """Locate an attached Kaggle dataset directory by slug, wherever Kaggle mounts it."""
    for root, dirs, _ in os.walk("/kaggle/input"):
        for d in dirs:
            if d.lower() in names:
                return os.path.join(root, d)
        if root.count(os.sep) > 6:
            dirs[:] = []
    raise FileNotFoundError(f"Attach one of {names} as notebook input")


AIROGS = find_input("glaucoma-dataset-eyepacs-airogs-light-v2")
SMDG = find_input("multichannel-glaucoma-benchmark-dataset")
RFMID = find_input("retinal-disease-classification")
RAO = "/kaggle/tmp/rao_mendeley"
os.makedirs(RAO, exist_ok=True)
zipfile.ZipFile(os.path.join(HERE, "data", "RFMiD_RAO_v2.zip")).extractall(RAO)
log(f"inputs: {AIROGS} | {SMDG} | {RFMID} | {RAO}")

M = {
    "glaucoma": E.build_glaucoma_airogs_light(AIROGS, external=E.load_smdg(SMDG), seed=0),
    "rvo": E.build_rvo_manifest(RFMID, RAO, seed=0),
}
log(f"RVO near-duplicates removed: {M['rvo'].attrs.get('near_duplicates_removed')}")
rows = []
for t, df in M.items():
    df.to_csv(f"/kaggle/working/manifest_{t}.csv", index=False)
    for (s, src), g in df.groupby(["split", "source"]):
        rows.append({"task": t, "split": s, "source": src, "n": len(g),
                     **{f"class_{c}": int((g.label == i).sum()) for i, c in enumerate(E.TASKS[t]["classes"])}})
pd.DataFrame(rows).to_csv("/kaggle/working/dataset_table_kaggle.csv", index=False)
log(pd.DataFrame(rows).to_string())

for t in M:
    M[t] = E.cache_images(M[t], CACHE, SIZE, PREPROCESS, workers=4)
log("cached")

dev = torch.device("cuda")
PLAN = [("glaucoma", b, 6) for b in ["efficientnet_b0", "convnext_tiny"]] + \
       [("rvo", b, 15) for b in ["resnet50", "efficientnet_b0", "convnext_tiny"]]
for t, b, ep in PLAN:
    for s in SEEDS:
        out = f"{OUT}/{t}/{b}/seed{s}"
        if os.path.exists(f"{out}/metrics.csv"):
            continue
        cfg = E.Cfg(task=t, backbone=b, size=SIZE, preprocess=PREPROCESS, epochs=ep, seed=s, workers=4)
        t0 = time.time()
        model = E.train_one(cfg, M[t], out, dev, log)
        E.evaluate(t, model, M[t], out, cfg, dev, N_BOOT)
        log(f"done {t}/{b}/seed{s} in {(time.time()-t0)/60:.1f} min")
        del model
        torch.cuda.empty_cache()

# CPU latency per backbone (architecture cost; same for every task up to the 1-5 output units)
lat = []
for b in ["resnet50", "efficientnet_b0", "convnext_tiny"]:
    ck = f"{OUT}/rvo/{b}/seed0/best.pt"
    m = E.make_model(b, 4)
    m.load_state_dict(torch.load(ck, map_location="cpu"))
    ms, params = E.cpu_latency(m, SIZE)
    lat.append({"backbone": b, "cpu_ms_per_image": ms, "params_M": params, "cpu": os.cpu_count(),
                "checkpoint_MB": os.path.getsize(ck) / 1e6})
pd.DataFrame(lat).to_csv("/kaggle/working/results_latency_kaggle.csv", index=False)
log(pd.DataFrame(lat).to_string())

keep = [f for pat in ["*.csv", "train_log_kaggle.txt", "runs/**/metrics.csv", "runs/**/config.json",
                      "runs/**/history.csv", "runs/**/pred_*.csv"]
        for f in glob.glob(f"/kaggle/working/{pat}", recursive=True)]
with zipfile.ZipFile("/kaggle/working/EyeRa_results_kaggle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in keep:
        z.write(f, os.path.relpath(f, "/kaggle/working"))
# drop checkpoints from the output to keep it small
for p in glob.glob(f"{OUT}/**/best.pt", recursive=True):
    os.remove(p)
log(f"ALL DONE: EyeRa_results_kaggle.zip with {len(keep)} files")
