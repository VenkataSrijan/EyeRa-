"""Aggregate EyeRa v2 Kaggle outputs (extracted to v2/A, v2/B, v2/C)."""
import glob, os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/eyera-/paper_experiments")
import eyera_exp as E

ROOT = "/home/claude/results/v2"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
E.TASKS.setdefault("rvo3", {"classes": ["Normal", "BRVO", "CRVO"]})

rows = []
for f in glob.glob(f"{ROOT}/*/runs/**/metrics*.csv", recursive=True):
    rel = os.path.relpath(f, ROOT).split(os.sep)          # G, runs, exp..., backbone, seedN, metrics*.csv
    exp = "/".join(rel[2:-3]); m = pd.read_csv(f)
    m["exp"] = exp; m["tta"] = os.path.basename(f) == "metrics_tta.csv"
    rows.append(m)
R = pd.concat(rows, ignore_index=True)
R.to_csv(f"{ROOT}/v2_all_seeds.csv", index=False)

KEYS = {"dr": ["qwk", "accuracy", "macro_f1", "rdr_auc"],
        "glaucoma": ["auc", "sens_at_95spec", "accuracy"],
        "rvo": ["macro_f1", "balanced_acc", "macro_auc", "sens_Normal", "sens_BRVO", "sens_CRVO", "sens_RAO"],
        "rvo3": ["macro_f1", "balanced_acc", "macro_auc", "sens_Normal", "sens_BRVO", "sens_CRVO"]}
out = []
for (exp, t, b, sp, tta), g in R.groupby(["exp", "task", "backbone", "split", "tta"]):
    rec = {"exp": exp, "task": t, "backbone": b, "split": sp, "tta": tta, "n": int(g.n.iloc[0]),
           "seeds": g.seed.nunique(), "ece_raw": g.ece_raw.mean(), "ece_cal": g.ece_cal.mean()}
    for k in KEYS[t]:
        if k in g:
            rec[k + "_mean"] = g[k].mean(); rec[k + "_sd"] = g[k].std(ddof=1)
            s0 = g[g.seed == 0]
            if len(s0) and k + "_lo" in s0:
                rec[k + "_lo0"], rec[k + "_hi0"] = s0[k + "_lo"].iloc[0], s0[k + "_hi"].iloc[0]
    out.append(rec)
S = pd.DataFrame(out)
S.to_csv(f"{ROOT}/v2_summary.csv", index=False)
for exp in sorted(S.exp.unique()):
    s = S[S.exp == exp]; t = s.task.iloc[0]
    cols = ["backbone", "split", "tta", "n", "seeds"] + [c for k in KEYS[t] for c in (k + "_mean", k + "_sd") if c in s] + ["ece_raw", "ece_cal"]
    print(f"\n=== {exp} ({t}) ===\n", s[cols].round(3).to_string(index=False))


def preds(exp, b, seed, split, tag=""):
    f = glob.glob(f"{ROOT}/*/runs/{exp}/{b}/seed{seed}/pred{tag}_{split}.csv")
    if not f:
        return None
    d = pd.read_csv(f[0]).sort_values("path")
    P = d[[c for c in d if c.startswith("p") and c[1:].isdigit()]].values
    return d.path.values, d.label.values, np.log(np.clip(P, 1e-8, 1))


def paired(exp, task, split, a, b, metric, tag=""):
    pa, pb = preds(exp, a, 0, split, tag), preds(exp, b, 0, split, tag)
    if pa is None or pb is None:
        return None
    assert (pa[0] == pb[0]).all()
    d, lo, hi, p = E.paired_bootstrap(task, pa[1], pa[2], pb[2], metric, n=2000)
    return {"exp": exp, "split": split, "A": a, "B": b, "metric": metric, "diff": d, "lo": lo, "hi": hi, "p": p}


tests = []
BB = ["resnet50", "efficientnet_b0", "convnext_tiny", "vit_small"]
plan = [("dr", "dr", ["test_internal", "test_IDRiD", "test_DDR"], "qwk"),
        ("glaucoma", "glaucoma", None, "auc"),
        ("rvo4", "rvo", ["test_internal", "test_JSIEC"], "macro_f1"),
        ("rvo3", "rvo3", ["test_internal", "test_JSIEC"], "macro_f1")]
for exp, task, splits, metric in plan:
    if splits is None:
        splits = sorted(S[(S.exp == exp)].split.unique())
    for sp in splits:
        for b in BB:
            if b != "convnext_tiny":
                r = paired(exp, task, sp, "convnext_tiny", b, metric)
                if r: tests.append(r)
# multi-source vs AIROGS-only on held-out sources (different experiments, same images)
for sp in ["test_G1020", "test_CRFO", "test_DRISHTI", "test_PAPILA", "test_sjchoi86"]:
    for b in ["convnext_tiny", "resnet50"]:
        pa, pb = preds("glaucoma_multisource", b, 0, sp), preds("glaucoma", b, 0, sp)
        if pa is not None and pb is not None and (pa[0] == pb[0]).all():
            d, lo, hi, p = E.paired_bootstrap("glaucoma", pa[1], pa[2], pb[2], "auc", n=2000)
            tests.append({"exp": "ms_vs_airogs", "split": sp, "A": b + "_ms", "B": b, "metric": "auc",
                          "diff": d, "lo": lo, "hi": hi, "p": p})
T = pd.DataFrame(tests)
T.to_csv(f"{ROOT}/v2_paired_tests.csv", index=False)
print("\n=== paired bootstrap (seed 0) ===\n", T.round(4).to_string(index=False))
