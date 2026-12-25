"""EyeRa paper experiments: data manifests, preprocessing, training, evaluation.

Every number reported in the paper must come from files this module writes.
"""
import os, glob, json, math, random, time, hashlib
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import cv2
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.metrics import (cohen_kappa_score, accuracy_score, f1_score,
                             roc_auc_score, roc_curve, balanced_accuracy_score,
                             recall_score, confusion_matrix)
from sklearn.model_selection import train_test_split

TASKS = {
    "dr":       {"classes": ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]},
    "glaucoma": {"classes": ["Non-glaucoma", "Glaucoma"]},
    "rvo":      {"classes": ["Normal", "BRVO", "CRVO", "RAO"]},
}
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_files(root, exts=IMG_EXT):
    out = []
    for e in exts:
        out += glob.glob(os.path.join(root, "**", f"*{e}"), recursive=True)
        out += glob.glob(os.path.join(root, "**", f"*{e.upper()}"), recursive=True)
    return sorted(set(out))


def index_by_stem(paths):
    idx = {}
    for p in paths:
        idx.setdefault(os.path.splitext(os.path.basename(p))[0].lower(), p)
    return idx


# ----------------------------------------------------------------------------
# Manifests: one DataFrame per task with columns path,label,split,source,group
# split in {train,val,test_internal,test_<external name>}
# ----------------------------------------------------------------------------

def stratified_split(df, seed, val=0.15, test=0.15, group_col=None):
    """Split df into train/val/test_internal, stratified by label, keeping groups together."""
    df = df.copy()
    if group_col is None:
        df["group"] = df["path"]
        group_col = "group"
    g = df.groupby(group_col)["label"].agg(lambda s: s.mode().iloc[0]).reset_index()
    tr, rest = train_test_split(g, test_size=val + test, stratify=g["label"], random_state=seed)
    va, te = train_test_split(rest, test_size=test / (val + test), stratify=rest["label"], random_state=seed)
    m = {**{k: "train" for k in tr[group_col]}, **{k: "val" for k in va[group_col]},
         **{k: "test_internal" for k in te[group_col]}}
    df["split"] = df[group_col].map(m)
    return df


def build_dr_manifest(aptos_dir, idrid_dir=None, messidor_dir=None, messidor_grades_csv=None, seed=0):
    # APTOS 2019: train.csv (id_code, diagnosis) + train_images/*.png
    csv = glob.glob(os.path.join(aptos_dir, "**", "train.csv"), recursive=True)[0]
    lab = pd.read_csv(csv)
    idx = index_by_stem(find_files(aptos_dir))
    rows = [{"path": idx[str(r.id_code).lower()], "label": int(r.diagnosis), "source": "APTOS"}
            for r in lab.itertuples() if str(r.id_code).lower() in idx]
    df = stratified_split(pd.DataFrame(rows), seed)
    parts = [df]

    if idrid_dir and os.path.isdir(idrid_dir):
        # IDRiD B. Disease Grading: CSVs with 'Image name' and 'Retinopathy grade'
        rows = []
        idx = index_by_stem(find_files(idrid_dir))
        for c in glob.glob(os.path.join(idrid_dir, "**", "*.csv"), recursive=True):
            t = pd.read_csv(c)
            t.columns = [x.strip() for x in t.columns]
            if "Image name" in t.columns and "Retinopathy grade" in t.columns:
                for r in t.itertuples(index=False):
                    k = str(r[t.columns.get_loc("Image name")]).strip().lower()
                    if k in idx:
                        rows.append({"path": idx[k], "label": int(r[t.columns.get_loc("Retinopathy grade")]),
                                     "source": "IDRiD", "split": "test_IDRiD"})
        if not rows:  # folder-per-class layout (e.g. Hugging Face export): leading digit = grade
            for p in find_files(idrid_dir):
                d = os.path.basename(os.path.dirname(p)).lower()
                if d[:1].isdigit():
                    rows.append({"path": p, "label": int(d[0]), "source": "IDRiD", "split": "test_IDRiD"})
                elif d[:2] in ("a_", "b_", "c_", "d_", "e_"):
                    rows.append({"path": p, "label": "abcde".index(d[0]), "source": "IDRiD", "split": "test_IDRiD"})
        if rows:
            parts.append(pd.DataFrame(rows))

    if messidor_dir and messidor_grades_csv and os.path.isdir(messidor_dir) and os.path.exists(messidor_grades_csv):
        # Google adjudicated grades: image_id, adjudicated_dr_grade, adjudicated_dme, adjudicated_gradable
        g = pd.read_csv(messidor_grades_csv)
        g = g[g["adjudicated_gradable"] == 1]
        idx = index_by_stem(find_files(messidor_dir))
        rows = [{"path": idx[os.path.splitext(str(r.image_id))[0].lower()], "label": int(r.adjudicated_dr_grade),
                 "source": "Messidor-2", "split": "test_Messidor-2"}
                for r in g.itertuples() if os.path.splitext(str(r.image_id))[0].lower() in idx]
        if rows:
            parts.append(pd.DataFrame(rows))
    out = pd.concat(parts, ignore_index=True)
    out["group"] = out["path"]
    return out


def build_glaucoma_manifest(refuge_dir, seed=0):
    """REFUGE: training images (Zeiss Visucam 500) -> train/val/test_internal;
    official validation+test images (Canon CR-2) -> test_REFUGE-Canon (camera shift).
    Labels: training folder names (Glaucoma / Non-Glaucoma, or g/n prefixes);
    validation/test from any CSV/XLSX with a filename column and a 0/1 label column."""
    files = find_files(refuge_dir)
    rows = []
    label_tables = {}
    for c in glob.glob(os.path.join(refuge_dir, "**", "*.csv"), recursive=True) + \
             glob.glob(os.path.join(refuge_dir, "**", "*.xlsx"), recursive=True):
        try:
            t = pd.read_csv(c) if c.endswith(".csv") else pd.read_excel(c)
        except Exception:
            continue
        cols = {x.lower(): x for x in t.columns}
        name_col = next((cols[k] for k in cols if "img" in k or "name" in k or "file" in k), None)
        lab_col = next((cols[k] for k in cols if "label" in k or "glaucoma" in k), None)
        if name_col and lab_col:
            for n, l in zip(t[name_col], t[lab_col]):
                label_tables[os.path.splitext(str(n))[0].lower()] = int(l)
    for p in files:
        low = p.lower()
        if any(s in low for s in ("mask", "disc_cup", "/gt/", "annotation")):
            continue
        stem = os.path.splitext(os.path.basename(p))[0].lower()
        parent = os.path.basename(os.path.dirname(p)).lower()
        is_train = "train" in low
        if parent in ("glaucoma", "g") or (is_train and stem.startswith("g")):
            lab = 1
        elif parent in ("non-glaucoma", "non_glaucoma", "n") or (is_train and stem.startswith("n")):
            lab = 0
        elif stem in label_tables:
            lab = label_tables[stem]
        else:
            continue
        rows.append({"path": p, "label": lab, "source": "REFUGE-train" if is_train else "REFUGE-Canon",
                     "is_train": is_train})
    df = pd.DataFrame(rows)
    tr = stratified_split(df[df.is_train].drop(columns="is_train"), seed)
    ex = df[~df.is_train].drop(columns="is_train").assign(split="test_REFUGE-Canon", group=lambda d: d["path"])
    return pd.concat([tr, ex], ignore_index=True)


def phash(path, size=16):
    """Perceptual + difference hash pair; both must match for two images to count as duplicates."""
    import imagehash
    im = Image.open(path).convert("L")
    return imagehash.phash(im, hash_size=size), imagehash.dhash(im, hash_size=size)


def build_rvo_manifest(rfmid_dir, rao_dir=None, seed=0, dup_threshold=16):
    """Normal / BRVO / CRVO / RAO.
    RFMiD (3 official splits merged, re-split by class): Normal = Disease_Risk 0;
    BRVO, CRVO columns; RAO = CRAO or BRAO columns if present. Images with more than one
    of the target labels are dropped. Extra RAO images from the Mendeley RAO dataset are
    added; near-duplicates (pHash) across sources share a group so they never cross splits."""
    rows = []
    idx = index_by_stem(find_files(rfmid_dir))
    for c in glob.glob(os.path.join(rfmid_dir, "**", "*Labels*.csv"), recursive=True):
        t = pd.read_csv(c)
        for r in t.to_dict("records"):
            k = str(r["ID"]).lower()
            if k not in idx:
                continue
            flags = {"BRVO": r.get("BRVO", 0) == 1, "CRVO": r.get("CRVO", 0) == 1,
                     "RAO": r.get("CRAO", 0) == 1 or r.get("BRAO", 0) == 1,
                     "Normal": r.get("Disease_Risk", 1) == 0}
            on = [n for n, v in flags.items() if v]
            if len(on) == 1:
                rows.append({"path": idx[k], "label": TASKS["rvo"]["classes"].index(on[0]), "source": "RFMiD"})
    if rao_dir and os.path.isdir(rao_dir):
        for p in find_files(rao_dir):
            low = p.lower()
            if "normal" in low or "control" in low:   # keep only RAO images from this set
                continue
            rows.append({"path": p, "label": 3, "source": "Mendeley-RAO"})
    df = pd.DataFrame(rows).drop_duplicates("path").reset_index(drop=True)

    # near-duplicate grouping (union-find on pHash distance)
    hashes = [phash(p) for p in df["path"]]
    parent = list(range(len(df)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if hashes[i][0] - hashes[j][0] <= dup_threshold and hashes[i][1] - hashes[j][1] <= dup_threshold:
                parent[find(i)] = find(j)
    df["group"] = [find(i) for i in range(len(df))]
    n_dup = len(df) - df["group"].nunique()
    # a group with conflicting labels is ambiguous: drop it
    conflict = df.groupby("group")["label"].nunique()
    df = df[~df["group"].isin(conflict[conflict > 1].index)]
    # one image per group is enough
    df = df.drop_duplicates("group").reset_index(drop=True)
    df = stratified_split(df, seed, group_col="group")
    df.attrs["near_duplicates_removed"] = int(n_dup)
    return df


# ----------------------------------------------------------------------------
# Preprocessing and caching
# ----------------------------------------------------------------------------

def crop_fov(img):
    """Crop to the circular field of view using a red-channel threshold, pad to square."""
    r = img[:, :, 0] if img.ndim == 3 else img
    mask = r > max(10, r.mean() * 0.1)
    ys, xs = np.where(mask)
    if len(xs) < 100:
        crop = img
    else:
        crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), dtype=crop.dtype)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
    return out


def enhance(img, mode):
    if mode == "none":
        return img
    if mode == "clahe":
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if mode == "ben":  # local-mean subtraction (Graham, 2015)
        sigma = img.shape[0] / 30
        return cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), sigma), -4, 128)
    raise ValueError(mode)


def cache_images(df, cache_root, size, mode, workers=8):
    """Write FOV-cropped, enhanced, resized copies once; return df with 'cpath'."""
    from concurrent.futures import ThreadPoolExecutor
    out_dir = os.path.join(cache_root, f"{mode}_{size}")
    os.makedirs(out_dir, exist_ok=True)

    def one(p):
        key = hashlib.md5(p.encode()).hexdigest() + ".jpg"
        dst = os.path.join(out_dir, key)
        if not os.path.exists(dst):
            im = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            im = crop_fov(im)
            im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
            im = enhance(im, mode)
            cv2.imwrite(dst, cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return dst
    with ThreadPoolExecutor(workers) as ex:
        cpaths = list(ex.map(one, df["path"]))
    df = df.copy(); df["cpath"] = cpaths
    return df


# ----------------------------------------------------------------------------
# Data and models
# ----------------------------------------------------------------------------
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class FundusDS(Dataset):
    def __init__(self, df, train, size):
        import torchvision.transforms.v2 as T
        self.p, self.y = df["cpath"].tolist(), df["label"].astype(int).tolist()
        aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(180),
               T.RandomAffine(0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
               T.ColorJitter(0.2, 0.2)] if train else []
        self.t = T.Compose([T.ToImage(), T.Resize((size, size), antialias=True), *aug,
                            T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.t(Image.open(self.p[i]).convert("RGB")), self.y[i]


BACKBONES = {
    "resnet50": "resnet50.a1_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
    "vit_small": "vit_small_patch16_384.augreg_in21k_ft_in1k",
}


def make_model(name, n_classes):
    return timm.create_model(BACKBONES.get(name, name), pretrained=os.environ.get("EYERA_PRETRAINED", "1") == "1",
                             num_classes=n_classes)


@dataclass
class Cfg:
    task: str
    backbone: str
    size: int = 384
    preprocess: str = "clahe"
    loss: str = "wce"          # ce | wce | focal
    epochs: int = 15
    patience: int = 4
    batch: int = 24
    lr: float = 3e-4
    wd: float = 0.05
    warmup: int = 1
    seed: int = 0
    workers: int = 2


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__(); self.w, self.g = weight, gamma

    def forward(self, logits, y):
        ce = nn.functional.cross_entropy(logits, y, weight=self.w, reduction="none")
        pt = torch.exp(-nn.functional.cross_entropy(logits, y, reduction="none"))
        return ((1 - pt) ** self.g * ce).mean()


def class_weights(y, n):
    c = np.bincount(y, minlength=n).astype(float)
    w = c.sum() / (n * np.maximum(c, 1))
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict(model, loader, device):
    model.eval(); L, Y = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            L.append(model(x.to(device, non_blocking=True)).float().cpu())
        Y.append(y)
    return torch.cat(L).numpy(), torch.cat(Y).numpy()


def selection_metric(task, logits, y):
    p = softmax(logits)
    if task == "dr":
        return cohen_kappa_score(y, p.argmax(1), weights="quadratic")
    if task == "glaucoma":
        return roc_auc_score(y, p[:, 1]) if len(set(y)) > 1 else 0.0
    return f1_score(y, p.argmax(1), average="macro")


def train_one(cfg: Cfg, df, out_dir, device=None, log=print):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg.seed)
    n = len(TASKS[cfg.task]["classes"])
    tr, va = df[df.split == "train"], df[df.split == "val"]
    dl_tr = DataLoader(FundusDS(tr, True, cfg.size), cfg.batch, shuffle=True, num_workers=cfg.workers,
                       pin_memory=True, drop_last=True, persistent_workers=cfg.workers > 0)
    dl_va = DataLoader(FundusDS(va, False, cfg.size), cfg.batch * 2, num_workers=cfg.workers, pin_memory=True)
    model = make_model(cfg.backbone, n).to(device)
    w = class_weights(tr["label"].values, n).to(device)
    crit = {"ce": nn.CrossEntropyLoss(), "wce": nn.CrossEntropyLoss(weight=w),
            "focal": FocalLoss(weight=w)}[cfg.loss]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    steps = cfg.epochs * len(dl_tr); warm = cfg.warmup * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, best_ep, bad = -1e9, -1, 0
    ckpt = os.path.join(out_dir, "best.pt"); os.makedirs(out_dir, exist_ok=True)
    hist = []
    for ep in range(cfg.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        lv, yv = predict(model, dl_va, device)
        m = selection_metric(cfg.task, lv, yv)
        hist.append({"epoch": ep, "train_loss": tot / len(dl_tr), "val_metric": m, "sec": time.time() - t0})
        log(f"[{cfg.task}/{cfg.backbone}/s{cfg.seed}] ep{ep} loss={tot/len(dl_tr):.4f} val={m:.4f} ({time.time()-t0:.0f}s)")
        if m > best:
            best, best_ep, bad = m, ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(torch.load(ckpt, map_location=device))
    pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**asdict(cfg), "best_epoch": best_ep, "best_val": best}, f, indent=2)
    return model


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def sens_at_spec(y, s, spec=0.95):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= 1 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits, y):
    t = torch.ones(1, requires_grad=True)
    L, Y = torch.tensor(logits), torch.tensor(y).long()
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)
    def closure():
        opt.zero_grad(); loss = nn.functional.cross_entropy(L / t.clamp(min=0.05), Y); loss.backward(); return loss
    opt.step(closure)
    return float(t.clamp(min=0.05).item())


def point_metrics(task, logits, y):
    p = softmax(logits); yhat = p.argmax(1); out = {}
    if task == "dr":
        out["qwk"] = cohen_kappa_score(y, yhat, weights="quadratic")
        out["accuracy"] = accuracy_score(y, yhat)
        out["macro_f1"] = f1_score(y, yhat, average="macro")
        ry = (y >= 2).astype(int)
        out["rdr_auc"] = roc_auc_score(ry, p[:, 2:].sum(1)) if len(set(ry)) > 1 else np.nan
    elif task == "glaucoma":
        out["auc"] = roc_auc_score(y, p[:, 1]) if len(set(y)) > 1 else np.nan
        out["sens_at_95spec"] = sens_at_spec(y, p[:, 1]) if len(set(y)) > 1 else np.nan
        out["accuracy"] = accuracy_score(y, yhat)
    else:
        k = p.shape[1]
        out["macro_f1"] = f1_score(y, yhat, average="macro", labels=range(k))
        out["balanced_acc"] = balanced_accuracy_score(y, yhat)
        try:
            out["macro_auc"] = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=range(k))
        except ValueError:
            out["macro_auc"] = np.nan
        for i, c in enumerate(TASKS.get(task, TASKS["rvo"])["classes"][:k]):
            out[f"sens_{c}"] = recall_score(y, yhat, labels=[i], average="macro", zero_division=0)
    return out


def bootstrap_ci(task, logits, y, n=1000, seed=0):
    rng = np.random.default_rng(seed); keys = None; samples = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        m = point_metrics(task, logits[i], y[i]); keys = list(m)
        samples.append([m[k] for k in keys])
    a = np.array(samples, dtype=float)
    return {k: (float(np.nanpercentile(a[:, j], 2.5)), float(np.nanpercentile(a[:, j], 97.5)))
            for j, k in enumerate(keys)}


@torch.no_grad()
def predict_tta(model, loader, device):
    """Average softmax over identity, horizontal and vertical flips; returns log-probabilities."""
    model.eval(); P, Y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p = sum(torch.softmax(model(v).float(), 1) for v in (x, torch.flip(x, [3]), torch.flip(x, [2]))) / 3
        P.append(torch.log(p.clamp_min(1e-8)).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def evaluate(task, model, df, out_dir, cfg, device=None, n_boot=1000, tta=False, tag=""):
    """Evaluate on every test split; temperature fitted on val. Writes predictions and metrics."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def loader(d):
        return DataLoader(FundusDS(d, False, cfg.size), cfg.batch * 2, num_workers=cfg.workers)
    pred_fn = predict_tta if tta else predict
    lv, yv = pred_fn(model, loader(df[df.split == "val"]), device)
    T = fit_temperature(lv, yv)
    rows = []
    for split in sorted(s for s in df.split.unique() if s.startswith("test")):
        d = df[df.split == split]
        if len(d) == 0:
            continue
        lt, yt = pred_fn(model, loader(d), device)
        pm, ci = point_metrics(task, lt, yt), bootstrap_ci(task, lt, yt, n_boot)
        p_raw, p_cal = softmax(lt), softmax(lt / T)
        rec = {"task": task, "backbone": cfg.backbone, "seed": cfg.seed, "size": cfg.size,
               "preprocess": cfg.preprocess, "loss": cfg.loss, "split": split, "n": len(yt), "tta": tta,
               "epochs": cfg.epochs,
               "temperature": T, "ece_raw": ece(p_raw, yt), "ece_cal": ece(p_cal, yt)}
        for k, v in pm.items():
            rec[k] = v; rec[k + "_lo"], rec[k + "_hi"] = ci.get(k, (np.nan, np.nan))
        rows.append(rec)
        pred = pd.DataFrame(p_raw, columns=[f"p{i}" for i in range(p_raw.shape[1])])
        pred.insert(0, "label", yt); pred.insert(0, "path", d["path"].values)
        pred.to_csv(os.path.join(out_dir, f"pred{tag}_{split}.csv"), index=False)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, f"metrics{tag}.csv"), index=False)
    return res


def delong_test(y, s1, s2):
    """Two-sided DeLong test for two correlated AUCs. Returns (auc1, auc2, p)."""
    from scipy.stats import norm
    y = np.asarray(y); pos, neg = y == 1, y == 0
    def comp(s):
        X, Y = s[pos], s[neg]
        v = (X[:, None] > Y[None, :]).astype(float) + 0.5 * (X[:, None] == Y[None, :])
        return v.mean(), v.mean(1), v.mean(0)
    a1, v10_1, v01_1 = comp(np.asarray(s1)); a2, v10_2, v01_2 = comp(np.asarray(s2))
    S10 = np.cov(np.vstack([v10_1, v10_2])); S01 = np.cov(np.vstack([v01_1, v01_2]))
    S = S10 / pos.sum() + S01 / neg.sum()
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a1 - a2) / np.sqrt(var) if var > 0 else 0.0
    return a1, a2, float(2 * (1 - norm.cdf(abs(z))))


def cpu_latency(model, size, n=30):
    model = model.cpu().eval(); x = torch.randn(1, 3, size, size)
    with torch.no_grad():
        for _ in range(3): model(x)
        t = []
        for _ in range(n):
            t0 = time.perf_counter(); model(x); t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1000), sum(p.numel() for p in model.parameters()) / 1e6


GLAUCOMA_POS = ("glaucoma", "rg", "positive", "1_glaucoma")
GLAUCOMA_NEG = ("normal", "non-glaucoma", "non_glaucoma", "nonglaucoma", "nrg", "negative", "healthy", "0_normal")


def folder_label_glaucoma(path):
    """Label from the nearest folder name that reads as glaucoma / non-glaucoma, else None."""
    for part in reversed(os.path.normpath(path).lower().split(os.sep)[:-1]):
        if part in GLAUCOMA_NEG or part.startswith(("non", "normal", "healthy", "nrg")):
            return 0
        if part in GLAUCOMA_POS or part.startswith(("glaucoma", "rg")):
            return 1
    return None


def build_glaucoma_manifest_generic(train_dir, external_dirs, seed=0):
    """Folder-labelled glaucoma data: train_dir -> train/val/test_internal; each external dir -> test_<name>."""
    def load(d, src):
        rows = []
        for p in find_files(d):
            l = folder_label_glaucoma(p)
            if l is not None:
                rows.append({"path": p, "label": l, "source": src})
        return pd.DataFrame(rows)
    parts = [stratified_split(load(train_dir, os.path.basename(train_dir.rstrip("/"))), seed)]
    for name, d in external_dirs.items():
        t = load(d, name)
        if len(t):
            parts.append(t.assign(split=f"test_{name}", group=lambda x: x["path"]))
    return pd.concat(parts, ignore_index=True)


def fetch_mendeley(dataset_id, version, out_dir):
    """Download all files of a public Mendeley Data dataset through its public API."""
    import requests, zipfile
    os.makedirs(out_dir, exist_ok=True)
    def walk(folder):
        r = requests.get(f"https://data.mendeley.com/public-api/datasets/{dataset_id}/files",
                         params={"folder_id": folder, "version": version}, timeout=60)
        r.raise_for_status()
        return r.json()
    def folders(parent):
        r = requests.get(f"https://data.mendeley.com/public-api/datasets/{dataset_id}/folders/{version}", timeout=60)
        return r.json() if r.ok else []
    items = walk("root")
    for f in folders("root"):
        items += walk(f["id"])
    for it in items:
        url = it.get("content_details", {}).get("download_url")
        name = it.get("filename")
        if not url or not name:
            continue
        dst = os.path.join(out_dir, name)
        if not os.path.exists(dst):
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(dst, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
        if dst.endswith(".zip"):
            zipfile.ZipFile(dst).extractall(out_dir)
    return out_dir


def build_glaucoma_airogs_light(airogs_dir, external=None, seed=0):
    """EyePACS-AIROGS-light-v2: official train/validation/test folders, classes RG (1) / NRG (0).
    external: optional dict name -> DataFrame(path,label) used as test_<name>."""
    rows = []
    for p in find_files(airogs_dir):
        parts = os.path.normpath(p).lower().split(os.sep)
        lab = folder_label_glaucoma(p)
        sp = next((s for s in ("train", "validation", "val", "test") if s in parts), None)
        if lab is None or sp is None:
            continue
        rows.append({"path": p, "label": lab, "source": "EyePACS-AIROGS-light-v2",
                     "split": {"train": "train", "validation": "val", "val": "val", "test": "test_internal"}[sp]})
    df = pd.DataFrame(rows); df["group"] = df["path"]
    parts = [df]
    for name, t in (external or {}).items():
        if len(t):
            parts.append(t.assign(split=f"test_{name}", group=t["path"], source=name))
    return pd.concat(parts, ignore_index=True)


def load_smdg(smdg_dir, exclude_prefixes=("EyePACS", "AIROGS", "OIA-ODIR", "ODIR")):
    """SMDG-19 (standardised multi-dataset glaucoma benchmark): returns per-source DataFrames
    from its metadata CSV. Sources derived from EyePACS are excluded to keep the test external."""
    csvs = [c for c in glob.glob(os.path.join(smdg_dir, "**", "*.csv"), recursive=True) if "meta" in c.lower()]
    if not csvs:
        return {}
    m = pd.read_csv(csvs[0])
    cols = {c.lower(): c for c in m.columns}
    name_c = next(cols[c] for c in cols if c in ("names", "name", "image", "filename", "fundus"))
    type_c = next(cols[c] for c in cols if c in ("types", "type", "label", "glaucoma"))
    idx = index_by_stem([p for p in find_files(smdg_dir) if "full-fundus" in p.lower() or "fundus" in p.lower()])
    out = {}
    for r in m[[name_c, type_c]].itertuples(index=False):
        stem = os.path.splitext(os.path.basename(str(r[0])))[0].lower()
        if stem not in idx or r[1] not in (0, 1):
            continue
        src = str(r[0]).split("-")[0].split("_")[0]
        if src.upper().startswith(tuple(x.upper() for x in exclude_prefixes)):
            continue
        out.setdefault(src, []).append({"path": idx[stem], "label": int(r[1])})
    return {k: pd.DataFrame(v) for k, v in out.items() if len(v) >= 50}


# ----------------------------------------------------------------------------
# v2 additions: DDR, JSIEC, multi-source glaucoma, Grad-CAM, paired tests
# ----------------------------------------------------------------------------

def build_ddr_test(ddr_dir):
    """DDR grading test split (grades 0-4; grade 5 = ungradable is dropped).
    Supports label lists '<image> <grade>' in .txt/.csv files, or folder-per-grade layouts."""
    idx = index_by_stem(find_files(ddr_dir))
    rows = []
    lists = [f for f in glob.glob(os.path.join(ddr_dir, "**", "*.txt"), recursive=True) +
             glob.glob(os.path.join(ddr_dir, "**", "*.csv"), recursive=True)
             if "test" in os.path.basename(f).lower()]
    for f in lists:
        for line in open(f, errors="ignore"):
            parts = line.replace(",", " ").split()
            if len(parts) < 2 or not parts[-1].strip().isdigit():
                continue
            k = os.path.splitext(os.path.basename(parts[0]))[0].lower()
            g = int(parts[-1])
            if k in idx and g <= 4:
                rows.append({"path": idx[k], "label": g})
    if not rows:  # folder-per-grade inside a 'test' directory
        for p in find_files(ddr_dir):
            parts = os.path.normpath(p).lower().split(os.sep)
            d = parts[-2]
            if "test" in parts and d[:1].isdigit() and int(d[0]) <= 4:
                rows.append({"path": p, "label": int(d[0])})
    if not rows:  # Kaggle rehost (mariaherrerot/ddrdataset): all graded images + DR_grading.csv
        for f in glob.glob(os.path.join(ddr_dir, "**", "*.csv"), recursive=True):
            t = pd.read_csv(f)
            if {"id_code", "diagnosis"} <= set(t.columns):
                for k, g in zip(t["id_code"], t["diagnosis"]):
                    k = os.path.splitext(os.path.basename(str(k)))[0].lower()
                    if k in idx and int(g) <= 4:
                        rows.append({"path": idx[k], "label": int(g)})
    df = pd.DataFrame(rows).drop_duplicates("path")
    print(f"[DDR] {len(df)} external images, grade counts {df['label'].value_counts().sort_index().tolist()}")
    return df.assign(source="DDR", split="test_DDR", group=df["path"])


JSIEC_CLASSES = {"0.0.normal": 0, "2.0.brvo": 1, "2.1.crvo": 2, "3.rao": 3}


def load_jsiec(jsiec_dir, classes=(0, 1, 2, 3)):
    """JSIEC 1000-image set: Normal / BRVO / CRVO / RAO folders, used as an external RVO test."""
    rows = []
    for p in find_files(jsiec_dir):
        d = os.path.basename(os.path.dirname(p)).lower()
        if d in JSIEC_CLASSES and JSIEC_CLASSES[d] in classes:
            rows.append({"path": p, "label": JSIEC_CLASSES[d]})
    df = pd.DataFrame(rows).drop_duplicates("path")
    return df.assign(source="JSIEC", split="test_JSIEC", group=df["path"])


def remove_near_duplicates_of(df, ref_paths, threshold=16):
    """Drop rows of df whose image is a near-duplicate of any reference image (pHash and dHash)."""
    ref = [phash(p) for p in ref_paths]
    keep = []
    for p in df["path"]:
        h = phash(p)
        keep.append(not any(h[0] - r[0] <= threshold and h[1] - r[1] <= threshold for r in ref))
    out = df[np.array(keep)].reset_index(drop=True)
    out.attrs.update(df.attrs); out.attrs["removed_as_external_duplicates"] = int(len(df) - len(out))
    return out


def build_rvo_v2(rfmid_dir, rao_dir, jsiec_dir, n_classes=4, seed=0):
    """RVO with a source-matched external test (JSIEC). JSIEC-derived images in the RAO set are excluded
    from training, and any remaining near-duplicates of JSIEC test images are removed."""
    if n_classes == 3:
        df = build_rvo_manifest(rfmid_dir, None, seed=seed)
        df = df[df.label < 3].reset_index(drop=True)
        df = stratified_split(df.drop(columns="split"), seed, group_col="group")
    else:
        tmp = rao_dir.rstrip("/") + "_nojsiec"
        if not os.path.isdir(tmp):
            os.makedirs(tmp, exist_ok=True)
            for p in find_files(rao_dir):
                if "jsiec" not in p.lower():
                    dst = os.path.join(tmp, os.path.relpath(p, rao_dir).replace(os.sep, "__"))
                    if not os.path.exists(dst):
                        os.symlink(p, dst)
        df = build_rvo_manifest(rfmid_dir, tmp, seed=seed)
    ext = load_jsiec(jsiec_dir, classes=tuple(range(n_classes)))
    df = remove_near_duplicates_of(df, ext["path"].tolist())
    n_rm = df.attrs.get("removed_as_external_duplicates", 0)
    out = pd.concat([df, ext], ignore_index=True)
    out.attrs["removed_as_external_duplicates"] = n_rm
    return out


SMDG_TRAIN_SOURCES = ("OIA", "BEH", "FIVES", "ORIGA", "REFUGE1")
SMDG_HELDOUT_SOURCES = ("G1020", "CRFO", "DRISHTI", "PAPILA", "sjchoi86")


def build_glaucoma_multisource(airogs_dir, smdg_dir, seed=0, train_sources=SMDG_TRAIN_SOURCES,
                               heldout_sources=SMDG_HELDOUT_SOURCES):
    """AIROGS-light-v2 plus five SMDG sources (80/20 train/val each) for training; the other five SMDG sources
    are held out completely. The AIROGS test split remains the internal test."""
    base = build_glaucoma_airogs_light(airogs_dir, external=None, seed=seed)
    smdg = load_smdg(smdg_dir)
    parts = [base]
    for name in train_sources:
        t = smdg[name].assign(source=name, group=lambda d: d["path"])
        tr, va = train_test_split(t, test_size=0.2, stratify=t["label"], random_state=seed)
        parts += [tr.assign(split="train"), va.assign(split="val")]
    for name in heldout_sources:
        parts.append(smdg[name].assign(source=name, split=f"test_{name}", group=lambda d: d["path"]))
    return pd.concat(parts, ignore_index=True)


def gradcam(model, x, target=None):
    """Grad-CAM on the last feature map of a timm CNN (forward_features / forward_head)."""
    model.eval()
    feats = model.forward_features(x)
    feats.retain_grad()
    logits = model.forward_head(feats)
    cls = logits.argmax(1) if target is None else torch.as_tensor(target, device=x.device)
    logits.gather(1, cls.view(-1, 1)).sum().backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats).sum(1))
    cam = cam / cam.flatten(1).max(1)[0].view(-1, 1, 1).clamp_min(1e-8)
    return cam.detach().cpu().numpy(), torch.softmax(logits.detach(), 1).cpu().numpy()


def gradcam_panel(model, rows, size, out_png, device, title_fn):
    """rows: list of (cache_path, label, caption). Writes a grid of image / Grad-CAM overlay pairs."""
    import torchvision.transforms.v2 as T
    tf = T.Compose([T.ToImage(), T.Resize((size, size), antialias=True), T.ToDtype(torch.float32, scale=True),
                    T.Normalize(MEAN, STD)])
    tiles = []
    for path, label, cap in rows:
        img = np.array(Image.open(path).convert("RGB").resize((size, size)))
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device).requires_grad_(False)
        cam, prob = gradcam(model, x, target=1)
        heat = cv2.resize(cam[0], (size, size))
        heat = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[:, :, ::-1]
        over = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
        pair = np.concatenate([img, over], 1)
        pair = cv2.putText(pair.copy(), title_fn(cap, label, prob[0, 1]), (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                           0.6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(pair)
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0)
    cv2.imwrite(out_png, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def paired_bootstrap(task, y, la, lb, metric, n=2000, seed=0):
    """Two-sided paired bootstrap p-value for metric(A) - metric(B) on the same test images."""
    rng = np.random.default_rng(seed)
    d0 = point_metrics(task, la, y)[metric] - point_metrics(task, lb, y)[metric]
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        diffs.append(point_metrics(task, la[i], y[i])[metric] - point_metrics(task, lb[i], y[i])[metric])
    diffs = np.array(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(d0), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(min(1.0, p))
