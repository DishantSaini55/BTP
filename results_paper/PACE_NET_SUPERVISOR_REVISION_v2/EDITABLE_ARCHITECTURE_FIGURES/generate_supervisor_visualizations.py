"""Generate supervisor-revision figures from saved results and selected frozen outputs.

The only forward passes in this script are the five reproducibly selected Phase 6B
qualitative windows at seed 20260928, which the user explicitly authorized. No
training, tuning, bulk official-test inference, or CRAFT computation is performed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

REPO = Path(__file__).resolve().parents[3]
PROJECT = Path(__file__).resolve().parents[1]
FIG = PROJECT / "HIGH_RESOLUTION_FIGURES"
DATASET = Path(r"D:\IDD-PeD-Evaluation")
E1_SPLIT = REPO / "results_paper/splits/gp6_from_scratch_v1/flow_splits.pkl"
E1_RUNS = REPO / "results_paper/runs/E1"
E1_SUMMARY = REPO / "results_paper/summary/E1_summary.csv"
E1_RUN_SUMMARY = REPO / "results_paper/summary/all_runs.csv"
E1_LATENCY = REPO / "results_paper/summary/E7_summary.csv"
AO_ROOT = REPO / "results_paper/AO_confirmation_v1"
AO_CANON = AO_ROOT / "OFFICIAL_TEST_RESULTS_v2/OFFICIAL_TEST_PER_WINDOW.csv"
AO_SUMMARY = PROJECT / "supporting_data/phase6b/OFFICIAL_TEST_MODEL_SUMMARY_v3.csv"
AO_SEEDS = PROJECT / "supporting_data/phase6b/OFFICIAL_TEST_SEED_RESULTS.csv"
AO_VIDEO = PROJECT / "supporting_data/phase6b/OFFICIAL_TEST_PER_VIDEO.csv"
AO_TRACK = PROJECT / "supporting_data/phase6b/OFFICIAL_TEST_PER_TRACK.csv"
AO_LATENCY = AO_ROOT / "AO_FINAL_LATENCY.csv"
CRAFT = REPO / "results_paper/phase_6d_craft_stage3_v1"
CRAFT_BANK = REPO / "results_paper/phase_6d_craft_stage2b_v1/SELECTED_FULL_TRAINING_BANK.npz"
AO_CHECKPOINTS = AO_ROOT
AO_CACHE = REPO / "results_paper/splits/ao_annotation_only_v1"
ANNOTATION_ROOT = DATASET / "annotations/IDDPedestrian"
GP6_VIDEO = DATASET / "videos/gopro/gp_set_0006/gp_set_0006_vid_0003.MP4"
FLOW_CONFIG = DATASET / "flow/cpu_farneback_c4_larger/farneback_config.json"

COLORS = {
    "ink": "#17324D", "muted": "#64798B", "rule": "#CBD5DF",
    "paper": "#FFFFFF", "panel": "#F5F8FB", "blue": "#3478A8",
    "cyan": "#35A5B8", "green": "#368C70", "orange": "#D98B2B",
    "purple": "#7757A5", "red": "#C85D58", "gray": "#8795A2",
}
E1_COLORS = ["#657786", "#3478A8", "#7757A5", "#D98B2B", "#35A5B8", "#368C70", "#C85D58"]
AO_COLORS = {"AO-0": "#3478A8", "AO-1": "#C85D58", "AO-2": "#35A5B8",
             "AO-3": "#368C70", "AO-RIDGE": "#7757A5", "AO-CP": "#D98B2B"}
SEED = 20260928
# Existing evaluator validations use an absolute MSE tolerance of 0.02 px² for
# float32 prediction artifacts; retain that fixed numerical tolerance here.
OFFICIAL_MSE_TOLERANCE = 0.02

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.2,
    "axes.titlesize": 8.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
    "legend.fontsize": 6.2, "svg.fonttype": "none",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def save(fig: plt.Figure, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / name
    fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(p.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(p.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def center(boxes: np.ndarray) -> np.ndarray:
    a = np.asarray(boxes, dtype=float)
    return np.stack(((a[..., 0] + a[..., 2]) / 2, (a[..., 1] + a[..., 3]) / 2), axis=-1)


def motion_descriptor(obs: np.ndarray) -> tuple[float, float]:
    c = center(obs)
    v = np.diff(c, axis=0)
    path = float(np.linalg.norm(v, axis=1).sum())
    linearity = float(np.linalg.norm(c[-1] - c[0]) / max(path, 1e-9))
    a = v[:max(1, len(v)//3)].mean(axis=0)
    b = v[-max(1, len(v)//3):].mean(axis=0)
    cosine = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
    turn = float(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return linearity, turn


def select_distinct(candidates: list[int], metric, maximize: bool,
                    chosen: set[int]) -> int:
    order = sorted(candidates, key=metric, reverse=maximize)
    for idx in order:
        if idx not in chosen:
            chosen.add(idx); return idx
    raise RuntimeError("No distinct sample remains for the predeclared qualitative categories.")


def load_e1_and_select():
    with E1_SPLIT.open("rb") as f:
        split = pickle.load(f)
    samples = split["test"]
    ids = [str(s["id"]) for s in samples]
    if len(set(ids)) != 217:
        raise AssertionError(f"Expected 217 unique frozen GP6 E1 windows, got {len(set(ids))}.")
    runs = {
        "MTN": E1_RUNS / "mtn_baseline/20260928",
        "PACE-Net": E1_RUNS / "pace_net_sage_plus_masc_plus_satie/20260928",
    }
    predictions = {}
    errors = {}
    for name, folder in runs.items():
        z = np.load(folder / "predictions.npz", allow_pickle=False)
        rows = read_csv(folder / "per_sample.csv")
        row_ids = [r["sample_id"] for r in rows]
        if row_ids != ids:
            raise AssertionError(f"Saved {name} prediction order does not match the frozen split.")
        if z["predictions"].shape != (217, 45, 4) or z["targets"].shape != (217, 45, 4):
            raise AssertionError(f"Unexpected saved {name} prediction dimensions.")
        pred = np.asarray(z["predictions"], dtype=np.float64)
        target = np.asarray(z["targets"], dtype=np.float64)
        if not np.all(np.isfinite(pred)) or not np.all(np.isfinite(target)):
            raise AssertionError(f"Non-finite saved {name} predictions.")
        if not np.allclose(target, np.stack([s["bbox"][15:] for s in samples]), atol=0.15):
            raise AssertionError(f"Saved {name} targets do not match split annotations.")
        mse = np.mean((pred - target) ** 2, axis=(1, 2))
        if not np.allclose(mse, [float(r["mse"]) for r in rows], atol=0.02, rtol=0):
            raise AssertionError(f"Saved {name} per-window metrics failed verification.")
        predictions[name] = pred
        errors[name] = mse
    cv_z = np.load(REPO / "results_paper/runs/B1/constant_velocity_last_3_frames/deterministic/predictions.npz", allow_pickle=False)
    cv_rows = read_csv(REPO / "results_paper/runs/B1/constant_velocity_last_3_frames/deterministic/per_sample.csv")
    if [r["sample_id"] for r in cv_rows] != ids:
        raise AssertionError("Saved full-input CV predictions do not match GP6 sample order.")
    cv = np.asarray(cv_z["predictions"], dtype=np.float64)
    cv_mse = np.mean((cv - np.stack([s["bbox"][15:] for s in samples])) ** 2, axis=(1, 2))
    if not np.allclose(cv_mse, [float(r["mse"]) for r in cv_rows], atol=0.02, rtol=0):
        raise AssertionError("Saved full-input CV predictions failed per-window checks.")
    predictions["CV"] = cv; errors["CV"] = cv_mse

    linears = [motion_descriptor(s["bbox"][:15])[0] for s in samples]
    turns = [motion_descriptor(s["bbox"][:15])[1] for s in samples]
    chosen: set[int] = set()
    selected: list[tuple[str, int, str]] = []
    # Fixed draw before rendering; sample selection does not depend on forecast errors.
    rng = np.random.default_rng(SEED)
    random_idx = int(rng.integers(0, len(samples)))
    chosen.add(random_idx); selected.append(("deterministic random", random_idx, "fixed RNG seed 20260928"))
    idx = select_distinct(list(range(len(samples))), lambda i: linears[i], True, chosen)
    selected.append(("approximately linear observed motion", idx, "maximum endpoint/path-length ratio"))
    idx = select_distinct(list(range(len(samples))), lambda i: turns[i], True, chosen)
    selected.append(("largest observed direction change", idx, "maximum angle between early and late mean velocity"))
    # Outcome-selected examples are expressly illustrative, not estimates or model selection.
    idx = select_distinct(list(range(len(samples))), lambda i: errors["PACE-Net"][i] - errors["MTN"][i], False, chosen)
    selected.append(("PACE success vs MTN", idx, "minimum paired per-window PACE-minus-MTN MSE"))
    idx = select_distinct(list(range(len(samples))), lambda i: errors["PACE-Net"][i], True, chosen)
    selected.append(("PACE high-error failure case", idx, "maximum PACE per-window MSE"))
    return samples, ids, predictions, errors, selected, linears, turns


def draw_scene_panel(ax, frame, sample, preds: dict[str, np.ndarray], target: np.ndarray,
                     title: str, metric_text: str):
    h, w = frame.shape[:2]
    obs_box = np.asarray(sample["bbox"][:15], dtype=float)
    obs = center(obs_box); gt = center(target)
    allpts = [obs, gt] + [center(v) for v in preds.values()]
    pts = np.concatenate(allpts)
    inside = pts[(pts[:, 0] >= 0) & (pts[:, 0] <= w) & (pts[:, 1] >= 0) & (pts[:, 1] <= h)]
    if len(inside) < 2:
        raise ValueError("Selected sample has no usable in-frame positions.")
    lo, hi = inside.min(0), inside.max(0)
    span = np.maximum(hi - lo, 60)
    margin = max(55, 0.3 * float(max(span)))
    cw = min(w, max(400, float(hi[0] - lo[0]) + 2 * margin, (float(hi[1] - lo[1]) + 2 * margin) * 16/9))
    ch = cw * 9/16
    cx, cy = (lo + hi) / 2
    left = int(np.clip(round(cx - cw/2), 0, max(0, w - round(cw))))
    top = int(np.clip(round(cy - ch/2), 0, max(0, h - round(ch))))
    right = min(w, left + round(cw)); bottom = min(h, top + round(ch))
    ax.imshow(frame[top:bottom, left:right], extent=(left, right, bottom, top), origin="upper")
    ax.plot(obs[:, 0], obs[:, 1], color=COLORS["blue"], lw=1.2, marker="o", ms=1.6, label="Observed (15)")
    ax.plot(gt[:, 0], gt[:, 1], color="#171717", lw=1.15, marker=".", ms=1.8, label="Ground truth (45)")
    style = {"MTN": (COLORS["purple"], "--"), "PACE-Net": (COLORS["red"], "-.") , "CV": (COLORS["orange"], ":")}
    for key, path in preds.items():
        col, ls = style[key]
        c = center(path)
        ax.plot(c[:, 0], c[:, 1], color=col, lw=1.05, ls=ls, marker="s" if key == "PACE-Net" else None,
                markevery=[-1] if key == "PACE-Net" else None, ms=2.0, label=key)
    x1, y1, x2, y2 = obs_box[-1]
    ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, ec="#FFFFFF", lw=0.8))
    ax.set_xlim(left, right); ax.set_ylim(bottom, top); ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=7.1, color=COLORS["ink"], weight="bold", pad=3)
    ax.text(0.02, 0.02, metric_text, transform=ax.transAxes, fontsize=5.3, va="bottom", color=COLORS["ink"],
            bbox={"boxstyle":"round,pad=.2", "facecolor":"white", "edgecolor":COLORS["rule"], "alpha":.92})


def make_e1_qualitative():
    samples, ids, preds, errors, selected, linears, turns = load_e1_and_select()
    cap = cv2.VideoCapture(str(GP6_VIDEO))
    if not cap.isOpened(): raise FileNotFoundError(GP6_VIDEO)
    rows = []; panels = []
    outdir = FIG / "dataset_frames"; outdir.mkdir(exist_ok=True)
    try:
        for panel_idx, (category, idx, rule) in enumerate(selected, 1):
            sample = samples[idx]; frame_no = int(sample["frames"][14])
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no); ok, bgr = cap.read()
            if not ok: raise RuntimeError(f"Video decode failed at frame {frame_no}")
            frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sid = ids[idx]
            panel_path = outdir / f"qual_gp6_supervisor_v4_{panel_idx}.png"
            cv2.imwrite(str(panel_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            panel_preds = {m: preds[m][idx] for m in ("MTN", "PACE-Net", "CV")}
            fig, ax = plt.subplots(figsize=(3.4, 2.1), facecolor="white")
            draw_scene_panel(ax, frame, sample, panel_preds, np.asarray(sample["bbox"])[15:], category,
                             f"PACE {errors['PACE-Net'][idx]:.0f} | MTN {errors['MTN'][idx]:.0f} | CV {errors['CV'][idx]:.0f} px$^2$")
            ax.legend(loc="lower left", fontsize=5.2, ncol=2, framealpha=.92)
            save(fig, f"e1_gp6_case_{panel_idx}_supervisor_v4")
            panels.append(panel_path)
            rows.append({"protocol":"full-input GP6 E1","category":category,"sample_id":sid,
                         "seed":SEED,"selection_rule":rule,"observed_linearity":linears[idx],
                         "observed_direction_change_rad":turns[idx],"frame":frame_no,
                         "track_id":sample["pid"],"PACE_MSE":errors["PACE-Net"][idx],
                         "MTN_MSE":errors["MTN"][idx],"CV_MSE":errors["CV"][idx],
                         "saved_prediction_source":"results_paper/runs/E1/.../predictions.npz; B1 CV predictions.npz"})
    finally: cap.release()
    fig = plt.figure(figsize=(7.2, 6.2), facecolor="white")
    gs = fig.add_gridspec(3, 4)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]),
            fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]),
            fig.add_subplot(gs[2, 1:3])]
    for ax, (category, idx, rule) in zip(axes, selected):
        sample=samples[idx]; frame_no=int(sample["frames"][14]); cap=cv2.VideoCapture(str(GP6_VIDEO)); cap.set(cv2.CAP_PROP_POS_FRAMES,frame_no); ok,bgr=cap.read(); cap.release()
        if not ok: raise RuntimeError(f"Could not reread GP6 frame {frame_no}")
        frame=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        pp={m:preds[m][idx] for m in ("MTN","PACE-Net","CV")}
        draw_scene_panel(ax,frame,sample,pp,np.asarray(sample["bbox"])[15:],category,
                         f"PACE {errors['PACE-Net'][idx]:.0f} | MTN {errors['MTN'][idx]:.0f} | CV {errors['CV'][idx]:.0f} px$^2$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.5,.065))
    fig.suptitle("Full-input GP6 qualitative forecasts · frozen seed 20260928",y=.99,weight="bold",color=COLORS["ink"])
    fig.text(.5,.005,"Five rule-selected windows; outcome-ranked examples are illustrative and not representative estimates.",ha="center",fontsize=5.5,color=COLORS["muted"])
    fig.subplots_adjust(left=.035,right=.99,top=.93,bottom=.12,hspace=.34,wspace=.07)
    save(fig,"qualitative_e1_gp6_supervisor_v4")
    write_csv(PROJECT/"QUALITATIVE_SAMPLE_MANIFEST_v4.csv",rows,list(rows[0]))
    return rows, panels


def model_center_mse(pred, target):
    pc=center(pred); tc=center(target)
    return float(np.mean(np.sum((pc-tc)**2,axis=-1)))


def cv_forecast(observed: np.ndarray) -> np.ndarray:
    velocity=(observed[:,-1,:]-observed[:,-3,:])/2.0
    return observed[:,-1:, :] + np.arange(1,46,dtype=np.float32)[None,:,None]*velocity[:,None,:]


def choose_official_samples(test, canonical):
    sid_to_idx={str(s):i for i,s in enumerate(test["sample_id"].tolist())}
    if len(sid_to_idx)!=2615 or set(sid_to_idx)!=set(canonical):
        raise AssertionError("Official annotation membership differs from canonical 2,615 windows.")
    obs=test["observed_boxes"]; tgt=test["future_boxes"]
    linears=[]; turns=[]
    for x in obs: l,t=motion_descriptor(x);linears.append(l);turns.append(t)
    cv=cv_forecast(obs)
    ao3_mse=np.array([canonical[str(s)]["AO-3"] for s in test["sample_id"]])
    cv_mse=np.array([canonical[str(s)]["AO-0"] for s in test["sample_id"]])
    delta=ao3_mse-cv_mse
    rng=np.random.default_rng(SEED+17)
    random_idx=int(rng.integers(0,len(obs)))
    chosen={random_idx}; out=[("fixed deterministic random",random_idx,"fixed RNG seed 20260945")]
    i=select_distinct(list(range(len(obs))),lambda j:linears[j],True,chosen);out.append(("approximately linear observed motion",i,"maximum endpoint/path-length ratio"))
    i=select_distinct(list(range(len(obs))),lambda j:turns[j],True,chosen);out.append(("largest observed direction change",i,"maximum angle between early and late mean velocity"))
    i=select_distinct(list(range(len(obs))),lambda j:delta[j],False,chosen);out.append(("AO-3 improvement illustration",i,"minimum AO-3 minus AO-0 canonical per-window MSE"))
    i=select_distinct(list(range(len(obs))),lambda j:delta[j],True,chosen);out.append(("AO-3 degradation illustration",i,"maximum AO-3 minus AO-0 canonical per-window MSE"))
    return out,linears,turns


def infer_selected_official():
    # Import after sys.path is explicit; exact frozen official evaluator helpers are used.
    sys.path.insert(0,str(REPO))
    from MTN.official_test_evaluator_v1 import build_official_test_arrays, validate_frozen_checkpoint
    from MTN import run_ao_v1
    from MTN.ao_models_v1 import constant_velocity_forecast
    test=build_official_test_arrays(ANNOTATION_ROOT)
    canonical_rows=read_csv(AO_CANON)
    canonical={}
    for r in canonical_rows:
        if int(r["seed"])==SEED:
            canonical.setdefault(r["sample_id"],{})[r["model_id"]]=float(r["mse"])
    if len(canonical)!=2615: raise AssertionError("Canonical selected-seed records do not cover 2,615 official windows.")
    if set(map(str,test["sample_id"]))!=set(canonical): raise AssertionError("Official annotations and saved test IDs differ.")
    selected,linears,turns=choose_official_samples(test,canonical)
    indexes=np.array([idx for _,idx,_ in selected],dtype=int)
    sample_ids=test["sample_id"][indexes].astype(str)
    targets=test["future_boxes"][indexes].astype(np.float32)
    observed=test["observed_boxes"][indexes].astype(np.float32)
    cv=constant_velocity_forecast(__import__('torch').from_numpy(observed)).numpy()
    cp=np.repeat(observed[:,-1:,:],45,axis=1).astype(np.float32)
    preds={"AO-0":cv,"AO-CP":cp}
    train,_,_=run_ao_v1._read_split(AO_CACHE.resolve())
    norm=run_ao_v1._train_only_normalization(train)
    mu=np.asarray(norm["mean"],dtype=np.float32);sd=np.asarray(norm["std"],dtype=np.float32)
    normalized=(observed-mu.reshape(1,1,4))/sd.reshape(1,1,4)
    ridge_path=AO_ROOT/"classical/AO-RIDGE/seed_20260928/ridge_coefficients.npz"
    with np.load(ridge_path,allow_pickle=False) as z:
        if float(z["alpha"])!=100.0: raise AssertionError("Frozen ridge alpha changed.")
        rel=normalized-normalized[:,-1:,:]
        f=np.concatenate((rel.reshape(len(rel),-1),normalized[:,-1,:]),axis=1).astype(np.float64)
        corr=((f-z["feature_mean"])/z["feature_std"])@z["coefficient"]+z["residual_mean"]
        corr=corr.reshape(len(f),45,4).astype(np.float32)
        cv_norm=constant_velocity_forecast(__import__('torch').from_numpy(normalized)).numpy()
        preds["AO-RIDGE"]=(cv_norm+corr)*sd.reshape(1,1,4)+mu.reshape(1,1,4)
    for model_id in ("AO-1","AO-2","AO-3"):
        model=validate_frozen_checkpoint(AO_CHECKPOINTS,model_id,SEED).eval()
        import torch
        with torch.no_grad(): normalized_pred=model(torch.from_numpy(normalized)).cpu().numpy()
        preds[model_id]=normalized_pred*sd.reshape(1,1,4)+mu.reshape(1,1,4)
    # Canonical metric agreement is required before these visualizations can be published.
    check_rows=[]
    for model_id,pred in preds.items():
        for j,sid in enumerate(sample_ids):
            mse=float(np.mean((pred[j]-targets[j])**2))
            expected=canonical[sid][model_id]
            diff=abs(mse-expected)
            check_rows.append({"sample_id":sid,"model_id":model_id,"seed":SEED,
                               "reproduced_mse":mse,"canonical_mse":expected,
                               "absolute_difference":diff,"tolerance_px2":OFFICIAL_MSE_TOLERANCE,
                               "tolerance_basis":"pre-existing evaluator float32 metric tolerance",
                               "pass":diff<=OFFICIAL_MSE_TOLERANCE})
            if diff>OFFICIAL_MSE_TOLERANCE:
                raise AssertionError(f"Selected official MSE mismatch {model_id} {sid}: {mse} vs {expected}")
    # Save only the selected 5 x 6 forecast records; no bulk prediction output is created.
    ordered={k:preds[k].astype(np.float32) for k in ("AO-0","AO-1","AO-2","AO-3","AO-RIDGE","AO-CP")}
    np.savez_compressed(PROJECT/"OFFICIAL_TEST_QUALITATIVE_PREDICTIONS_seed20260928.npz",
                        sample_ids=sample_ids,observed=observed,targets=targets,**ordered)
    write_csv(PROJECT/"OFFICIAL_TEST_QUALITATIVE_CONSISTENCY.csv",check_rows,list(check_rows[0]))
    rows=[]
    fig,axs=plt.subplots(3,2,figsize=(7.2,7.0),facecolor="white")
    for ax,(category,idx,rule),j in zip(axs.flat,selected,range(len(selected))):
        obs=center(observed[j]);gt=center(targets[j]);ax.plot(obs[:,0],obs[:,1],color=COLORS["blue"],marker="o",ms=2,lw=1.2,label="Observed")
        ax.plot(gt[:,0],gt[:,1],color="#222222",marker=".",ms=2,lw=1.1,label="Ground truth")
        for model_id in ("AO-0","AO-1","AO-2","AO-3","AO-RIDGE","AO-CP"):
            c=center(ordered[model_id][j]);ax.plot(c[:,0],c[:,1],color=AO_COLORS[model_id],lw=.95,ls="--" if model_id in ("AO-1","AO-CP") else "-",label=model_id)
        ax.set_aspect("equal",adjustable="datalim");ax.invert_yaxis();ax.grid(alpha=.18,lw=.4)
        ax.set_xlabel("x (pixels)");ax.set_ylabel("y (pixels)")
        sid=sample_ids[j]; ax.set_title(f"{category} · {sid.split('/')[-2]} · {sid.split('/')[-1]}",fontsize=6.6,weight="bold",color=COLORS["ink"])
        m={key:float(np.mean((ordered[key][j]-targets[j])**2)) for key in ordered}
        ax.text(.02,.02,"AO-0/CV %.0f · AO-3 %.0f px²"%(m["AO-0"],m["AO-3"]),transform=ax.transAxes,fontsize=5.1,
                bbox={"boxstyle":"round,pad=.15","facecolor":"white","edgecolor":COLORS["rule"],"alpha":.9})
        rows.append({"protocol":"Phase 6B annotation-only official test","category":category,"sample_id":sid,"seed":SEED,
                     "selection_rule":rule,"observed_linearity":linears[idx],"observed_direction_change_rad":turns[idx],
                     **{f"{k}_mse":m[k] for k in m},"prediction_file":"OFFICIAL_TEST_QUALITATIVE_PREDICTIONS_seed20260928.npz"})
    axs.flat[-1].axis("off"); handles,labels=axs.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.02))
    fig.suptitle("Phase 6B · annotation-only official-test trajectories",y=.99,weight="bold",color=COLORS["ink"])
    fig.text(.5,.002,"Coordinate-space only: official videos were unavailable locally. Selected outputs match canonical errors within 0.02 px² (pre-existing float32 tolerance).",ha="center",fontsize=5.3,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.065,1,.97));save(fig,"phase6b_qualitative_coordinates_supervisor_v2")
    write_csv(PROJECT/"OFFICIAL_QUALITATIVE_SAMPLE_MANIFEST.csv",rows,list(rows[0]))
    return rows,check_rows,test


def make_flow_figure(e1_manifest):
    # Use the E1 linearity case (selected before looking at image texture); compute dense Farneback flow.
    row=next(r for r in e1_manifest if r["category"]=="approximately linear observed motion")
    with E1_SPLIT.open("rb") as f: samples=pickle.load(f)["test"]
    sample=next(s for s in samples if s["id"]==row["sample_id"])
    frame_ids=[int(sample["frames"][13]),int(sample["frames"][14])]
    cap=cv2.VideoCapture(str(GP6_VIDEO)); gray=[]; rgb=None
    for n in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES,n);ok,bgr=cap.read()
        if not ok: cap.release();raise RuntimeError(f"Could not decode optical-flow frame {n}")
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); gray.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY))
    cap.release()
    cfg={}
    if FLOW_CONFIG.exists(): cfg=json.loads(FLOW_CONFIG.read_text(encoding="utf-8"))
    flow=cv2.calcOpticalFlowFarneback(gray[0],gray[1],None,
        float(cfg.get("pyr_scale",.5)),int(cfg.get("levels",3)),int(cfg.get("winsize",15)),
        int(cfg.get("iterations",3)),int(cfg.get("poly_n",5)),float(cfg.get("poly_sigma",1.2)),int(cfg.get("flags",0)))
    h,w=gray[0].shape; step=max(48,round(w/30)); yy,xx=np.mgrid[step//2:h:step,step//2:w:step]
    uu=flow[yy,xx,0];vv=flow[yy,xx,1]
    obs=np.asarray(sample["bbox"][:15]); x1,y1,x2,y2=obs[-1]
    roi=(xx>=x1)&(xx<=x2)&(yy>=y1)&(yy<=y2)
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.0),facecolor="white")
    full_mag=np.hypot(uu,vv);active=full_mag>1.8
    axs[0].imshow(rgb);axs[0].quiver(xx[active],yy[active],uu[active],vv[active],color="#F7C948",angles="xy",scale_units="xy",scale=1,width=.0018)
    axs[0].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,ec="#FF4F40",lw=1.2))
    axs[0].set_title("Full-frame optical flow",color=COLORS["ink"],weight="bold")
    crop_w=max(180,int((x2-x1)*5));crop_h=max(180,int((y2-y1)*5));cx=(x1+x2)/2;cy=(y1+y2)/2
    l=int(np.clip(cx-crop_w/2,0,w-crop_w));t=int(np.clip(cy-crop_h/2,0,h-crop_h));r=min(w,l+crop_w);b=min(h,t+crop_h)
    axs[1].imshow(rgb[t:b,l:r],extent=(l,r,b,t),origin="upper")
    local_step=max(4,int(min(x2-x1,y2-y1)/8))
    local_x,local_y=np.meshgrid(np.arange(max(0,int(x1)),min(w,int(x2))+1,local_step),
                                np.arange(max(0,int(y1)),min(h,int(y2))+1,local_step))
    local_u=flow[local_y,local_x,0];local_v=flow[local_y,local_x,1]
    local_mag=np.hypot(local_u,local_v);local_active=local_mag>.12
    axs[1].quiver(local_x[local_active],local_y[local_active],local_u[local_active],local_v[local_active],
                  color="#F7C948",angles="xy",scale_units="xy",scale=1,width=.006)
    axs[1].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,ec="#FF4F40",lw=1.0))
    axs[1].set_xlim(l,r);axs[1].set_ylim(b,t);axs[1].set_title("Annotated pedestrian region",color=COLORS["ink"],weight="bold")
    for ax in axs: ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle("Real GP6 frame pair · computed Farneback flow",y=.99,weight="bold",color=COLORS["ink"])
    fig.text(.5,.01,"Computed from adjacent local RGB video frames; this visualization is not a new model input or attribution map.",ha="center",fontsize=5.5,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.045,1,.94));save(fig,"dataset_flow_inputs_supervisor_v3")
    return {"sample_id":sample["id"],"video_id":sample["video"],"frame_pair":frame_ids,"track_id":sample["pid"],"farneback_config":str(FLOW_CONFIG)}


def chart_e1():
    summary=read_csv(E1_SUMMARY)
    models=["MTN (baseline)","PACE-Net without SATIE (SAGE + MASC)","PACE-Net (SAGE + MASC + SATIE)","PACE-Net with ROUTE","PACE-Net with ROUTE and SATIE"]
    rows={r["model"]:r for r in summary}
    colors=E1_COLORS[1:6]
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.0),facecolor="white")
    x=np.arange(len(models));w=.24
    for j,(metric,sd,label) in enumerate((("mse_mean","mse_sample_std","MSE"),("cmse_mean","cmse_sample_std","C-MSE"),("cfmse_mean","cfmse_sample_std","CF-MSE"))):
        ax=axs[0,0];ax.bar(x+(j-1)*w,[float(rows[m][metric]) for m in models],w,
            yerr=[float(rows[m][sd]) for m in models],capsize=2,color=colors,alpha=[.55,.78,1][j],label=label)
    axs[0,0].set_title("Ten-seed full-input GP6 results");axs[0,0].set_ylabel("Squared pixels");axs[0,0].set_xticks(x);axs[0,0].set_xticklabels(["MTN","SAGE+MASC","+SATIE","ROUTE","ROUTE+SATIE"],rotation=24,ha="right");axs[0,0].legend(ncol=3,frameon=False)
    # Seed-wise error dots and interval bars from all_runs.csv.
    runs=read_csv(E1_RUN_SUMMARY);model_alias={"MTN (baseline)":"MTN (baseline)","PACE-Net without SATIE (SAGE + MASC)":"PACE-Net without SATIE (SAGE + MASC)","PACE-Net (SAGE + MASC + SATIE)":"PACE-Net (SAGE + MASC + SATIE)","PACE-Net with ROUTE":"PACE-Net with ROUTE","PACE-Net with ROUTE and SATIE":"PACE-Net with ROUTE and SATIE"}
    ax=axs[0,1]
    for i,m in enumerate(models):
        vals=[float(r["mse"]) for r in runs if r["model"]==m]
        ax.scatter(np.full(len(vals),i)+np.linspace(-.08,.08,len(vals)),vals,s=12,color=colors[i],alpha=.8,zorder=3)
        ax.errorbar(i,np.mean(vals),yerr=np.std(vals,ddof=1),fmt="D",ms=3,capsize=3,color=COLORS["ink"],lw=.8,zorder=4)
    ax.set_title("Seed-wise MSE · mean ± sample SD");ax.set_ylabel("MSE (px$^2$)");ax.set_xticks(x);ax.set_xticklabels(["MTN","SAGE+MASC","+SATIE","ROUTE","ROUTE+SATIE"],rotation=24,ha="right")
    # Horizon: all saved prediction files, grouped by seed before uncertainty summary.
    paths={"MTN":("mtn_baseline",COLORS["blue"]),"SAGE+MASC":("pace_net_without_satie_sage_plus_masc",COLORS["purple"]),
           "SAGE+MASC+SATIE":("pace_net_sage_plus_masc_plus_satie",COLORS["red"]),"ROUTE":("pace_net_with_route",COLORS["orange"]),"ROUTE+SATIE":("pace_net_with_route_and_satie",COLORS["cyan"])}
    ax=axs[1,0];hs=np.arange(1,46)
    for label,(folder,color) in paths.items():
        curves=[]
        for sd in range(SEED,SEED+10):
            z=np.load(E1_RUNS/f"{folder}/{sd}/predictions.npz",allow_pickle=False)
            err=(z["predictions"].astype(np.float64)-z["targets"].astype(np.float64))**2
            curves.append(err.mean(axis=(0,2)))
        vals=np.stack(curves);mean=vals.mean(0);sdv=vals.std(0,ddof=1)
        ax.plot(hs,mean,color=color,lw=1,label=label);ax.fill_between(hs,mean-sdv,mean+sdv,color=color,alpha=.10)
    ax.set_title("Prediction-horizon MSE");ax.set_xlabel("Future frame");ax.set_ylabel("MSE (px$^2$)");ax.legend(fontsize=5.3,ncol=2,frameon=False)
    # Gate rate by frozen PACE seed.
    ax=axs[1,1];gate_dir=E1_RUNS/"pace_net_sage_plus_masc_plus_satie"
    gates=[]
    for sd in range(SEED,SEED+10):
        m=json.loads((gate_dir/str(sd)/"metrics.json").read_text(encoding="utf-8"));gates.append(float(m["admission_rate"]))
    ax.bar(np.arange(10),gates,color=COLORS["green"],width=.72)
    ax.set_xticks(np.arange(10));ax.set_xticklabels([str(s)[-2:] for s in range(SEED,SEED+10)])
    ax.set_ylim(0,1.05);ax.set_title("SAGE admission rate by seed");ax.set_ylabel("Admitted fraction");ax.set_xlabel("Seed suffix")
    fig.suptitle("Full-input experiment · frozen E1 results",y=.99,weight="bold",color=COLORS["ink"])
    fig.text(.5,.005,"GP6 held-out video; E1 metrics are separate from annotation-only Phase 6B. Shading shows seed SD at each horizon.",ha="center",fontsize=5.4,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.035,1,.955));save(fig,"e1_results_dashboard_supervisor_v2")


def chart_efficiency_and_latency():
    runs=read_csv(E1_RUN_SUMMARY);lat=read_csv(E1_LATENCY)
    # Map exact E1 summary labels and their measured parameter counts.
    labels=["MTN (baseline)","PACE-Net without SATIE (SAGE + MASC)","PACE-Net (SAGE + MASC + SATIE)","PACE-Net with ROUTE","PACE-Net with ROUTE and SATIE"]
    means={r["model"]:float(r["mse_mean"]) for r in read_csv(E1_SUMMARY)}
    by={m: [r for r in runs if r["model"]==m] for m in labels}
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.85),facecolor="white")
    for i,m in enumerate(labels):
        n=int(by[m][0]["parameters"]); y=means[m]
        axs[0].scatter(n,y,s=44,color=E1_COLORS[i+1],edgecolor="white",linewidth=.6,zorder=3)
        short=["MTN","SAGE+MASC","+SATIE","ROUTE","ROUTE+SATIE"][i]
        axs[0].annotate(short,(n,y),xytext=(4,4),textcoords="offset points",fontsize=5.7)
    axs[0].set_title("Parameter count vs. mean MSE");axs[0].set_xlabel("Unique trainable parameters");axs[0].set_ylabel("GP6 MSE (px$^2$)");axs[0].grid(alpha=.18)
    ax=axs[1]
    names=list(dict.fromkeys(r["model"] for r in lat));x=np.arange(len(names));w=.34
    for j,batch in enumerate(("1","8")):
        vals=[]
        for m in names:
            rr=next(r for r in lat if r["model"]==m and r["batch_size"]==batch)
            vals.append(float(rr["median_ms"]))
        ax.bar(x+(j-.5)*w,vals,w,label=f"batch {batch}",color=[COLORS["blue"],COLORS["cyan"]][j])
    ax.set_xticks(x);ax.set_xticklabels([n.replace("PACE-Net ","").replace(" (SAGE + MASC)","") for n in names],rotation=24,ha="right",fontsize=5.2)
    ax.set_ylabel("Median latency (ms)");ax.set_title("CPU latency · batch 1 and 8");ax.legend(frameon=False)
    fig.suptitle("Efficiency measurements from frozen E1 artifacts",y=1.02,weight="bold",color=COLORS["ink"])
    fig.text(.5,-.01,"Intel i5-8365U · 4 threads · 50 warm-ups · 500 timed iterations; latency is total batch-call time.",ha="center",fontsize=5.3,color=COLORS["muted"])
    fig.tight_layout();save(fig,"e1_efficiency_latency_supervisor_v2")


def chart_official():
    summary=read_csv(AO_SUMMARY);models=["AO-0","AO-1","AO-2","AO-3","AO-RIDGE","AO-CP"]
    sm={r["model_id"]:r for r in summary};x=np.arange(len(models));w=.24
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.0),facecolor="white")
    ax=axs[0,0]
    seeds=read_csv(AO_SEEDS)
    for j,(metric,label) in enumerate((("mse","MSE"),("cmse","C-MSE"),("cfmse","CF-MSE"))):
        means=[];sds=[]
        for m in models:
            vals=[float(r[metric]) for r in seeds if r["model_id"]==m]
            means.append(float(sm[m][f"{metric}_mean"]) if f"{metric}_mean" in sm[m] else float(np.mean(vals)))
            sds.append(float(np.std(vals,ddof=1)) if len(vals)>1 else 0.0)
        ax.bar(x+(j-1)*w,means,w,yerr=sds,capsize=2,
               color=[AO_COLORS[m] for m in models],alpha=[.50,.76,1][j],label=label)
    ax.set_xticks(x);ax.set_xticklabels(models,rotation=22,ha="right");ax.set_ylabel("Squared pixels");ax.set_title("Phase 6B · canonical means ± SD");ax.legend(ncol=3,frameon=False)
    ax=axs[0,1]
    for i,m in enumerate(models):
        vals=[float(r["mse"]) for r in seeds if r["model_id"]==m]
        ax.scatter(np.full(len(vals),i)+np.linspace(-.07,.07,len(vals)),vals,s=12,color=AO_COLORS[m],zorder=3)
        if len(vals)>1: ax.errorbar(i,np.mean(vals),yerr=np.std(vals,ddof=1),fmt="D",ms=3,color=COLORS["ink"],capsize=3,lw=.8)
    ax.set_title("Seed-wise official MSE");ax.set_ylabel("MSE (px$^2$)");ax.set_xticks(x);ax.set_xticklabels(models,rotation=22,ha="right")
    # Fixed-seed, per-window error distributions are descriptive and clustered.
    windows=[r for r in read_csv(AO_CANON) if int(r["seed"])==SEED]
    data=[[float(r["mse"]) for r in windows if r["model_id"]==m] for m in models]
    ax=axs[1,0];bp=ax.boxplot(data,tick_labels=models,showfliers=False,patch_artist=True,medianprops={"color":"#172A3A","linewidth":.9})
    for patch,m in zip(bp["boxes"],models):patch.set_facecolor(AO_COLORS[m]);patch.set_alpha(.65)
    ax.set_yscale("log");ax.set_ylabel("Window MSE (px$^2$, log scale)");ax.set_title("Official-test window distribution · seed 20260928");ax.tick_params(axis="x",rotation=22)
    # Horizon-by-model means; seed result table is the canonical source.
    ax=axs[1,1];hs=(1,15,30,45)
    for m in models:
        vals=[]
        for h in hs:
            col=f"horizon_{h}_mse"; arr=[float(r[col]) for r in seeds if r["model_id"]==m]
            vals.append(float(np.mean(arr)))
        ax.plot(hs,vals,marker="o",ms=2.8,lw=1,color=AO_COLORS[m],label=m)
    ax.set_title("Horizon MSE");ax.set_xlabel("Future frame");ax.set_ylabel("MSE (px$^2$)");ax.legend(ncol=2,fontsize=5.1,frameon=False)
    fig.suptitle("Annotation-only Phase 6B · official-test results",y=.99,weight="bold",color=COLORS["ink"])
    fig.text(.5,.005,"13 videos / 861 tracks / 2,615 windows. C-MSE and CF-MSE use Euclidean centre metrics; do not combine with E1.",ha="center",fontsize=5.3,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.035,1,.955));save(fig,"phase6b_results_dashboard_supervisor_v2")
    # Macro results and video-specific plot as transparent supplementary figures.
    video=read_csv(AO_VIDEO);videos=sorted({r["video_id"] for r in video});fig,ax=plt.subplots(figsize=(7.2,3.3),facecolor="white")
    for m in models:
        vals=[]
        for v in videos:
            rr=[r for r in video if r["model_id"]==m and r["video_id"]==v]
            vals.append(float(np.mean([float(x["mse"]) for x in rr])) if rr else np.nan)
        ax.plot(np.arange(len(videos)),vals,marker="o",ms=2.5,lw=.9,color=AO_COLORS[m],label=m)
    ax.set_xticks(np.arange(len(videos)));ax.set_xticklabels([v.replace("gp_set_", "GP") for v in videos],rotation=45,ha="right",fontsize=5.4)
    ax.set_ylabel("Per-video MSE (px$^2$)");ax.set_title("Phase 6B per-video error · seed-averaged neural models");ax.legend(ncol=3,frameon=False)
    fig.text(.5,.005,"Lines connect video-level means; each video contributes a different number of windows.",ha="center",fontsize=5.4,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.04,1,1));save(fig,"phase6b_per_video_supervisor_v2")
    lat=read_csv(AO_LATENCY);fig,axs=plt.subplots(1,2,figsize=(5.8,2.4),facecolor="white")
    for ax,batch in zip(axs,("1","8")):
        rr=[r for r in lat if r["batch_size"]==batch];labels=[r["model"] for r in rr];vals=[float(r["median_ms"]) for r in rr]
        ax.bar(labels,vals,color=[AO_COLORS.get(x,COLORS["blue"]) for x in labels]);ax.set_title(f"Batch {batch}");ax.set_ylabel("Median ms")
    fig.suptitle("Phase 6A frozen-checkpoint CPU benchmark",y=1.03,weight="bold")
    fig.text(.5,-.02,"Intel i5-8365U · 4 threads · 50 warm-ups · 500 iterations; official test data not loaded during timing.",ha="center",fontsize=5.2,color=COLORS["muted"])
    fig.tight_layout();save(fig,"phase6b_cpu_latency_supervisor_v2")


def craft_chart():
    # Compact workflow view of the already completed, bounded development analysis.
    fig,ax=plt.subplots(figsize=(7.2,1.85),facecolor="white");ax.set_xlim(0,12);ax.set_ylim(0,3);ax.axis("off")
    stages=[
        (0.25,"Saved AO-3 FFN\nactivations","988 train · 432 GP7",COLORS["blue"]),
        (2.65,"Rank-4 NMF","train fit · held-out NNLS",COLORS["purple"]),
        (5.05,"Numeric concepts\nC1–C4","temporal coefficients",COLORS["cyan"]),
        (7.45,"Recursive screen","C1 unsupported;\nC2–C4 supported",COLORS["orange"]),
        (9.85,"Sensitivity +\nfidelity","Sobol / insertion /\ndeletion",COLORS["green"]),
    ]
    for x,title,body,color in stages:
        p=FancyBboxPatch((x,.85),1.75,1.25,boxstyle="round,pad=.08,rounding_size=.10",fc="white",ec=color,lw=1.1)
        ax.add_patch(p);ax.text(x+.875,1.69,title,ha="center",va="center",fontsize=7.2,weight="bold",color=COLORS["ink"])
        ax.text(x+.875,1.14,body,ha="center",va="center",fontsize=5.8,color=COLORS["muted"])
    for x in (2.0,4.4,6.8,9.2):
        ax.add_patch(FancyArrowPatch((x,1.48),(x+.55,1.48),arrowstyle="-|>",mutation_scale=9,color=COLORS["muted"],lw=.9))
    ax.text(6,.34,"Exploratory CRAFT-inspired adaptation · frozen AO-3 seed 20260928 · development data only",
            ha="center",fontsize=6.0,color=COLORS["muted"])
    fig.suptitle("Trajectory concept analysis workflow",y=.99,weight="bold",color=COLORS["ink"])
    save(fig,"craft_workflow_supervisor_v2")
    # Concept coefficient profiles from saved Stage 2B bank, development only.
    z=np.load(CRAFT_BANK,allow_pickle=False);coefs=z["train_coefficients"][0]
    fig,axs=plt.subplots(2,2,figsize=(7.2,4.2),sharex=True,facecolor="white")
    for i,ax in enumerate(axs.flat):
        x=coefs[:,:,i];mean=x.mean(0);lo=np.quantile(x,.1,axis=0);hi=np.quantile(x,.9,axis=0)
        ax.fill_between(np.arange(1,16),lo,hi,color=[COLORS["blue"],COLORS["purple"],COLORS["green"],COLORS["orange"]][i],alpha=.18)
        ax.plot(np.arange(1,16),mean,color=[COLORS["blue"],COLORS["purple"],COLORS["green"],COLORS["orange"]][i],lw=1.3)
        ax.set_title(f"C{i+1} · numeric parent concept",color=COLORS["ink"],weight="bold");ax.set_xlabel("Observed-time token");ax.set_ylabel("Mean coefficient")
    fig.suptitle("AO-3 Stage 2B · training coefficient profiles",y=.99,weight="bold",color=COLORS["ink"])
    fig.text(.5,.005,"Mean with 10th–90th percentile across 988 training windows; numeric IDs only, not semantic attributions.",ha="center",fontsize=5.4,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.04,1,.95));save(fig,"craft_parent_profiles_supervisor_v2")
    # Recursive support status display: criteria are imported from saved CSV.
    rec=read_csv(CRAFT/"RECURSIVE_CONCEPT_RESULTS.csv");parents=sorted({r["parent_concept"] for r in rec if r["seed"] not in ("stability","")})
    fig,ax=plt.subplots(figsize=(7.2,2.6),facecolor="white");ax.set_xlim(0,10);ax.set_ylim(0,5);ax.axis("off")
    for i,p in enumerate(parents):
        y=4.35-i*1.05
        box=FancyBboxPatch((.4,y-.3),1.3,.6,boxstyle="round,pad=.08",fc="#F2F5F8",ec=COLORS["purple"],lw=1)
        ax.add_patch(box);ax.text(1.05,y,p,ha="center",va="center",weight="bold",color=COLORS["ink"])
        rr=[r for r in rec if r["parent_concept"]==p and r["seed"]=="stability"]
        supported=(rr and "supported=True" in rr[0]["warning_text"])
        children=[r for r in rec if r["parent_concept"]==p and r["seed"]=="20260928"]
        if not children: continue
        if not supported:
            ax.add_patch(FancyArrowPatch((1.8,y),(3.2,y),arrowstyle="-|>",mutation_scale=9,color=COLORS["red"],linestyle="--"))
            ax.text(3.4,y,"child fit unsupported (fixed iteration cap)",va="center",fontsize=6.2,color=COLORS["red"])
        else:
            for j,ch in enumerate(children):
                cy=y+(j-(len(children)-1)/2)*.3
                ax.add_patch(FancyArrowPatch((1.8,y),(3.2,cy),arrowstyle="-|>",mutation_scale=7,color=COLORS["green"],lw=.8))
                ax.add_patch(FancyBboxPatch((3.3,cy-.12),.7,.24,boxstyle="round,pad=.03",fc="#ECF7F2",ec=COLORS["green"],lw=.6))
                ax.text(3.65,cy,f"{p}.{j+1}",ha="center",va="center",fontsize=5.6)
                ax.text(4.2,cy,f"rank {ch['rank']} · rel.err {float(ch['relative_fit_error']):.3f}",va="center",fontsize=5.8,color=COLORS["muted"])
    ax.text(.4,4.9,"Parent → recursively fitted earlier-layer children",fontsize=8.5,weight="bold",color=COLORS["ink"])
    ax.text(.4,.12,"AO-3 frozen seed 20260928 · development activations only · unsupported branches are not interpreted as hierarchies",fontsize=5.8,color=COLORS["muted"])
    save(fig,"craft_recursive_hierarchy_supervisor_v2")
    # Motion correlation heatmap, no semantic naming.
    assoc=read_csv(CRAFT/"MOTION_ASSOCIATIONS.csv");cs=sorted({r["concept"] for r in assoc});ds=list(dict.fromkeys(r["descriptor"] for r in assoc))
    mat=np.array([[float(next(r["spearman_rho"] for r in assoc if r["concept"]==c and r["descriptor"]==d)) for d in ds] for c in cs])
    fig,ax=plt.subplots(figsize=(7.2,2.75),facecolor="white");im=ax.imshow(mat,cmap="coolwarm",vmin=-.6,vmax=.6,aspect="auto")
    ax.set_yticks(range(len(cs)),cs);ax.set_xticks(range(len(ds)),[d.replace("_px","\npx").replace("_per_observed_step","\nper step").replace("_per_step2","\nper step²").replace("_rad","\nrad") for d in ds],rotation=0,fontsize=5.1)
    for i in range(len(cs)):
        for j in range(len(ds)):ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",fontsize=5.3,color="black")
    fig.colorbar(im,ax=ax,label="Spearman ρ",shrink=.82);ax.set_title("Observation-descriptor associations · numeric concepts",color=COLORS["ink"],weight="bold")
    fig.text(.5,.005,"988 development windows; overlapping tracks make window-level p-values descriptive. No concept receives a semantic label.",ha="center",fontsize=5.2,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.05,1,1));save(fig,"craft_motion_associations_supervisor_v2")
    # Sobol total-order estimates.
    sob=read_csv(CRAFT/"SOBOL_IMPORTANCE.csv");outs=list(dict.fromkeys(r["output"] for r in sob));concepts=["C1","C2","C3","C4"]
    fig,axs=plt.subplots(2,2,figsize=(7.2,4.2),facecolor="white")
    for ax,out in zip(axs.flat,outs):
        rr=[r for r in sob if r["output"]==out];vals=[float(next(r["total_order_index"] for r in rr if r["concept"]==c) or 0) for c in concepts]
        ax.bar(concepts,vals,color=[COLORS["blue"],COLORS["purple"],COLORS["green"],COLORS["orange"]]);ax.set_title(out.replace("_"," "),fontsize=6.5);ax.set_ylabel("Total-order index")
    fig.suptitle("CRAFT-inspired sensitivity · AO-3 development set",y=.99,weight="bold",color=COLORS["ink"])
    fig.text(.5,.005,"Jansen estimates with fixed intervention distribution and N=128; indices apply to the reconstructed FFN activation branch only.",ha="center",fontsize=5.2,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.04,1,.95));save(fig,"craft_sobol_supervisor_v2")
    # Absolute changes from saved intervention table.
    eff=read_csv(CRAFT/"ABSOLUTE_INTERVENTION_EFFECTS.csv");outs=list(dict.fromkeys(r["output"] for r in eff));interventions=list(dict.fromkeys(r["intervention"] for r in eff))
    fig,ax=plt.subplots(figsize=(7.2,3.1),facecolor="white");x=np.arange(len(outs));w=.8/len(interventions)
    for i,it in enumerate(interventions):
        vals=[]
        for out in outs:
            rr=next((r for r in eff if r["output"]==out and r["intervention"]==it),None)
            vals.append(float(rr["absolute_change_from_original"]) if rr else 0)
        ax.bar(x+(i-(len(interventions)-1)/2)*w,vals,w,label=it.replace("_"," "))
    ax.set_xticks(x);ax.set_xticklabels([o.replace("_","\n") for o in outs],fontsize=5.8);ax.set_ylabel("Absolute output change (native units)");ax.set_title("Full-reconstruction and zero-activation effects");ax.legend(ncol=3,frameon=False)
    fig.text(.5,.005,"One fixed GP7 development window; scalar-output effects do not establish causal concept importance.",ha="center",fontsize=5.1,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.05,1,1));save(fig,"craft_absolute_effects_supervisor_v2")
    # Insertion/deletion distances; show saved mode/order curves, not recomputed outputs.
    fidelity=read_csv(CRAFT/"FIDELITY_RESULTS.csv");outnames=list(dict.fromkeys(r["output"] for r in fidelity if r["step"].isdigit()))
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.0),facecolor="white")
    for ax,mode in zip(axs,("insertion","deletion")):
        for out in outnames:
            rr=[r for r in fidelity if r["output"]==out and r["mode"]==mode and r["order_method"] in ("sobol","reverse") and r["step"].isdigit()]
            if not rr:continue
            for method,ls in (("sobol","-"),("reverse","--")):
                rrs=sorted([r for r in rr if r["order_method"]==method],key=lambda r:int(r["step"]))
                if rrs:ax.plot([int(r["step"]) for r in rrs],[float(r["distance_from_original"]) for r in rrs],marker="o",ms=2,lw=.8,ls=ls,label=f"{out.replace('_',' ')} · {method}")
        ax.set_title(mode.capitalize());ax.set_xlabel("Active concepts");ax.set_ylabel("Distance from original output");ax.grid(alpha=.15)
    axs[1].legend(ncol=2,fontsize=4.4,frameon=False)
    fig.suptitle("Saved insertion/deletion fidelity screen · AO-3",y=.99,weight="bold",color=COLORS["ink"])
    fig.text(.5,.005,"Seven of eight declared screens passed; final-displacement-norm deletion failed. Ordered display from saved development results.",ha="center",fontsize=5.1,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.045,1,.94));save(fig,"craft_fidelity_supervisor_v2")
    # Representative trajectories from exact saved Phase 6D training rows, coordinate-only.
    train=np.load(AO_CACHE/"train.npz",allow_pickle=False)
    keys=train.files
    obs_key=next(k for k in keys if "observed" in k); fut_key=next(k for k in keys if "future" in k)
    obs=train[obs_key];fut=train[fut_key]
    rep=read_csv(CRAFT/"REPRESENTATIVE_TRAIN_TRAJECTORIES.csv")
    fig,axs=plt.subplots(2,2,figsize=(5.6,4.2),facecolor="white")
    for ax,r in zip(axs.flat,rep[:4]):
        i=int(r["train_row"]);a=center(obs[i]);b=center(fut[i]);ax.plot(a[:,0],a[:,1],"o-",color=COLORS["blue"],ms=2,lw=1,label="Observed");ax.plot(b[:,0],b[:,1],".-",color=COLORS["orange"],ms=2,lw=1,label="Training future")
        ax.invert_yaxis();ax.set_aspect("equal",adjustable="datalim");ax.set_title(f"{r['concept']} · training example",fontsize=6.5,weight="bold");ax.set_xlabel("x (px)");ax.set_ylabel("y (px)")
    axs.flat[0].legend(frameon=False,fontsize=5.3)
    fig.suptitle("Training trajectories associated with numeric AO-3 concepts",y=.99,weight="bold",color=COLORS["ink"])
    fig.text(.5,.005,"Selected by saved mean coefficient; trajectories are observed labels, not future-intent or concept-meaning claims.",ha="center",fontsize=5.1,color=COLORS["muted"])
    fig.tight_layout(rect=(0,.04,1,.95));save(fig,"craft_representative_trajectories_supervisor_v2")


def make_module_figures():
    def box(ax,xy,w,h,title,body,color):
        p=FancyBboxPatch(xy,w,h,boxstyle="round,pad=.02,rounding_size=.08",fc="white",ec=color,lw=1.15)
        ax.add_patch(p);ax.text(xy[0]+w/2,xy[1]+h*.68,title,ha="center",va="center",fontsize=8,weight="bold",color=COLORS["ink"])
        ax.text(xy[0]+w/2,xy[1]+h*.30,body,ha="center",va="center",fontsize=6.5,color=COLORS["muted"])
    def arrow(ax,a,b,color=COLORS["muted"]):ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=10,color=color,lw=1.0))
    # SAGE: exact gate inputs and hard evaluation decision. Labels fit within every box.
    fig,ax=plt.subplots(figsize=(7.2,2.2),facecolor="white");ax.set_xlim(0,12);ax.set_ylim(0,3);ax.axis("off")
    box(ax,(.25,1.72),2.5,.72,"Context vector",r"$c\in\mathbb{R}^{32}$",COLORS["purple"])
    box(ax,(.25,.55),2.5,.72,"Last observed\nbox",r"$x_T\in\mathbb{R}^{4}$",COLORS["blue"])
    box(ax,(3.25,1.1),2.5,1.0,"Admission MLP",r"$36\to16\to2$" + "\n626 parameters",COLORS["orange"])
    box(ax,(6.45,1.1),1.9,1.0,"Hard decision",r"$g\in\{0,1\}$",COLORS["green"])
    box(ax,(9.3,1.75),2.45,.68,"Admit context",r"$\tilde c=g c$",COLORS["green"])
    box(ax,(9.3,.45),2.45,.68,"Reject context",r"$g=0$" + "\nzero attention weight",COLORS["red"])
    arrow(ax,(2.75,2.05),(3.25,1.75),COLORS["purple"]);arrow(ax,(2.75,.9),(3.25,1.45),COLORS["blue"]);arrow(ax,(5.75,1.6),(6.45,1.6));arrow(ax,(8.35,1.65),(9.3,2.05),COLORS["green"]);arrow(ax,(8.35,1.45),(9.3,.8),COLORS["red"])
    ax.text(6,2.75,"Training: straight-through Gumbel-softmax | Evaluation: argmax",ha="center",fontsize=6,color=COLORS["muted"])
    fig.suptitle("SAGE: sample-wise admission gate",y=.99,weight="bold",color=COLORS["ink"]);save(fig,"module_sage_supervisor_v3")
    # MASC: appended token and key mask in the existing decoder memory attention.
    fig,ax=plt.subplots(figsize=(7.2,2.35),facecolor="white");ax.set_xlim(0,10);ax.set_ylim(0,3.1);ax.axis("off")
    box(ax,(.25,1.85),2.0,.72,"Trajectory memory",r"$M_{traj}:15\times32$",COLORS["blue"])
    box(ax,(.25,.65),2.0,.72,"Gated context",r"$g c\in\mathbb{R}^{32}$",COLORS["purple"])
    box(ax,(3.0,1.2),2.0,.9,"Append + speed bias",r"$M=[M_{traj};gc]+m_L$",COLORS["green"])
    box(ax,(5.75,1.2),1.8,.9,"Source mask",r"$\mu=[1^{15},g]$",COLORS["orange"])
    box(ax,(8.15,1.2),1.55,.9,"Decoder memory",r"$16\times32$",COLORS["cyan"])
    arrow(ax,(2.25,2.2),(3.0,1.8),COLORS["blue"]);arrow(ax,(2.25,1.0),(3.0,1.5),COLORS["purple"]);arrow(ax,(5.0,1.65),(5.75,1.65));arrow(ax,(7.55,1.65),(8.15,1.65),COLORS["cyan"])
    ax.text(6.65,.48,r"Rejected key receives $-\infty$ attention score → zero weight",ha="center",fontsize=6,color=COLORS["muted"])
    fig.suptitle("MASC · source-masked memory augmentation",y=.99,weight="bold",color=COLORS["ink"]);save(fig,"module_masc_supervisor_v2")


def dataset_provenance(e1_rows, official_rows, panels, flow_info):
    rows=[]
    rows.append({"dataset":"IDD-PeD","protocol":"full-input GP6 E1","video_id":"gp_set_0006_vid_0003","frame_number":1429,"track_id":"gp_6933",
                 "image_source":str(REPO/"results_paper/figures_paper/assets/frame_with_labels.png"),
                 "annotation_source":str(REPO/"results_paper/figures_paper/assets/README.md")+" and scene_labels.json (saved GP6 bbox/context provenance)",
                 "figure":"pace_overall_architecture","output_image":str(FIG/"dataset_frames/architecture_gp6_real_frame.png"),
                 "selection_category":"fixed architecture thumbnail; source window gp_set_0006/gp_set_0006_vid_0003/gp_6933/01415/01474"})
    for i,r in enumerate(e1_rows,1):
        rows.append({"dataset":"IDD-PeD","protocol":"full-input GP6 E1","video_id":"gp_set_0006_vid_0003","frame_number":r["frame"],"track_id":r["track_id"],
                     "image_source":str(GP6_VIDEO),"annotation_source":str(E1_SPLIT)+" (saved bbox/frame annotations)",
                     "figure":"qualitative_e1_gp6_supervisor_v2","output_image":str(panels[i-1]),"selection_category":r["category"]})
    rows.append({"dataset":"IDD-PeD","protocol":"full-input GP6 E1","video_id":flow_info["video_id"],"frame_number":";".join(map(str,flow_info["frame_pair"])),"track_id":flow_info["track_id"],
                 "image_source":str(GP6_VIDEO),"annotation_source":str(E1_SPLIT)+" (saved bbox/frame annotations)",
                 "figure":"dataset_flow_inputs_supervisor_v2","output_image":"computed Farneback flow overlay","selection_category":"linear observed-motion sample"})
    # Official phase is coordinate-only; no test video image was accessed.
    for r in official_rows:
        rows.append({"dataset":"IDD-PeD","protocol":"Phase 6B annotation-only official test","video_id":r["sample_id"].split("/")[1],"frame_number":"not available in output panel","track_id":r["sample_id"].split("/")[2].replace("track_",""),
                     "image_source":"none; official raw videos unavailable and not accessed","annotation_source":str(ANNOTATION_ROOT)+" pedestrian XML via frozen Phase 6B evaluator",
                     "figure":"phase6b_qualitative_coordinates_supervisor_v2","output_image":"coordinate-space plot; no dataset image","selection_category":r["category"]})
    fields=list(rows[0]);write_csv(PROJECT/"DATASET_IMAGE_PROVENANCE.csv",rows,fields)


def main():
    for p in (E1_SPLIT,AO_CANON,AO_SUMMARY,AO_SEEDS,AO_VIDEO,AO_LATENCY,CRAFT_BANK):
        if not p.is_file():raise FileNotFoundError(p)
    e1_rows,panels=make_e1_qualitative()
    pred_path=PROJECT/"OFFICIAL_TEST_QUALITATIVE_PREDICTIONS_seed20260928.npz"
    manifest_path=PROJECT/"OFFICIAL_QUALITATIVE_SAMPLE_MANIFEST.csv"
    consistency_path=PROJECT/"OFFICIAL_TEST_QUALITATIVE_CONSISTENCY.csv"
    if pred_path.is_file() and manifest_path.is_file() and consistency_path.is_file():
        # Reuse already verified selected-window predictions; do not repeat forward passes.
        official_rows=read_csv(manifest_path);checks=read_csv(consistency_path)
        z=np.load(pred_path,allow_pickle=False)
        if len(official_rows)!=5 or len(set(r["sample_id"] for r in official_rows))!=5:
            raise AssertionError("Saved official qualitative manifest must contain five unique windows.")
        if set(map(str,z["sample_ids"]))!={r["sample_id"] for r in official_rows}:
            raise AssertionError("Saved official prediction IDs differ from their manifest.")
        if z["observed"].shape!=(5,15,4) or z["targets"].shape!=(5,45,4):
            raise AssertionError("Saved selected official coordinate dimensions are invalid.")
        if len(checks)!=30 or any(r["pass"].lower()!="true" or float(r["absolute_difference"])>OFFICIAL_MSE_TOLERANCE for r in checks):
            raise AssertionError("Saved official MSE consistency gate is incomplete or failed.")
        canonical_seed={r["sample_id"] for r in read_csv(AO_CANON) if int(r["seed"])==SEED}
        if not {r["sample_id"] for r in official_rows}.issubset(canonical_seed):
            raise AssertionError("Saved official qualitative IDs are absent from canonical results.")
        official_count=2615
    else:
        official_rows,checks,test=infer_selected_official()
        official_count=len(test["sample_id"])
    flow_info=make_flow_figure(e1_rows)
    chart_e1();chart_efficiency_and_latency();chart_official();craft_chart();make_module_figures()
    dataset_provenance(e1_rows,official_rows,panels,flow_info)
    print(json.dumps({"e1_windows":217,"official_windows":official_count,"official_selected":len(official_rows),
                      "selected_consistency_checks":len(checks),"max_official_mse_difference":max(r["absolute_difference"] for r in checks),
                      "e1_cases":len(e1_rows),"flow":flow_info,"outputs":len(list(FIG.glob("*_supervisor_v2.*")))},indent=2))


if __name__=="__main__": main()
