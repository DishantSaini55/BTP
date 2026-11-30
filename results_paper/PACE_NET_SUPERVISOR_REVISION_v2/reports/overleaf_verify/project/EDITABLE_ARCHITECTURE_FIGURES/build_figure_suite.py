"""Build publication figures from the frozen manuscript and experiment artifacts.

No model forward pass or training is performed. The qualitative panels use saved
E1 predictions and decode the exact, already-selected GP6 video frames.
"""
from __future__ import annotations

import csv
import pickle
import textwrap
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.colors import TwoSlopeNorm
from PIL import Image, ImageDraw


PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
FIG = PROJECT / "HIGH_RESOLUTION_FIGURES"
FRAME_DIR = FIG / "dataset_frames"
VIDEO = Path(r"D:\IDD-PeD-Evaluation\videos\gopro\gp_set_0006\gp_set_0006_vid_0003.MP4")
FLOW_SPLIT = REPO / "results_paper" / "splits" / "gp6_from_scratch_v1" / "flow_splits.pkl"
E1_RUNS = REPO / "results_paper" / "runs" / "E1"
SELECTION_CSV = REPO / "results_paper" / "qualitative" / "OVERLAYS_seed20260928.csv"
SOURCE_THUMB = REPO / "results_paper" / "figures_paper" / "assets" / "frame_with_labels.png"
CRAFT_DIR = REPO / "results_paper" / "phase_6d_craft_stage3_v1"
PHASE6B_VIDEO = PROJECT / "supporting_data" / "phase6b" / "OFFICIAL_TEST_PER_VIDEO.csv"

COL = {
    "ink": "#18324B", "muted": "#5D7183", "rule": "#D7E1EA", "paper": "#FFFFFF",
    "panel": "#F7FAFC", "traj": "#3976A8", "speed": "#D8902F",
    "ego": "#287FA7", "ped": "#2A9D8F", "context": "#7654A3",
    "gate": "#D56F55", "memory": "#3D966E", "decoder": "#46627C",
    "residual": "#B97827", "gt": "#15936F", "pace": "#8351A1",
    "mtn": "#62758A", "route": "#B8782B", "ao0": "#5E7182",
    "ao1": "#D36B52", "ao2": "#4D78A8", "ao3": "#2D9688",
    "ridge": "#7A62A5", "aocp": "#D39B32", "white": "#FFFFFF",
}
CONCEPT_COLORS = ["#466F9C", "#7D5BA6", "#279786", "#D39235"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 7,
    "legend.fontsize": 6.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "pace-net-figure-suite-v2",
    "axes.linewidth": 0.65,
})


def rounded(ax, x, y, w, h, face, edge=None, lw=0.8, radius=0.12, ls="-"):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0.03,rounding_size={radius}",
                       facecolor=face, edgecolor=edge or face, linewidth=lw,
                       linestyle=ls, zorder=2)
    ax.add_patch(p)
    return p


def card(ax, x, y, w, h, title, body="", color=None, *, edge=None,
         title_size=8, body_size=6.8, align="center", ls="-"):
    color = color or COL["panel"]
    patch = rounded(ax, x, y, w, h, color, edge or COL["rule"], 0.8, 0.12, ls)
    if body:
        ax.text(x + w/2, y + h*0.76, title, ha="center", va="center",
                color=COL["ink"], fontsize=title_size, weight="bold", linespacing=1.05,
                zorder=3)
        ax.text(x + w/2, y + h*0.22, body, ha="center", va="center",
                color=COL["muted"], fontsize=body_size, linespacing=1.1,
                zorder=3)
    else:
        ax.text(x + w/2, y + h/2, title, ha="center", va="center",
                color=COL["ink"], fontsize=title_size, weight="bold",
                linespacing=1.05, zorder=3)
    return patch


def arrow(ax, p1, p2, color=None, *, lw=1.15, ls="-", rad=0.0,
          mutation=9, z=4):
    color = color or COL["muted"]
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=mutation,
                        linewidth=lw, color=color, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=z)
    ax.add_patch(a)
    return a


def elbow(ax, points, color=None, *, lw=1.0, ls="-", mutation=8):
    color = color or COL["muted"]
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw,
                linestyle=ls, solid_capstyle="round", zorder=3)
    arrow(ax, points[-2], points[-1], color, lw=lw, ls=ls, mutation=mutation)


def base_figure(name, figsize, xlim=None, ylim=None):
    fig, ax = plt.subplots(figsize=figsize, facecolor=COL["paper"])
    ax.set_facecolor(COL["paper"])
    if xlim is not None: ax.set_xlim(*xlim)
    if ylim is not None: ax.set_ylim(*ylim)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def save_triplet(fig, stem, *, tight=True):
    out = FIG / stem
    kw = {"bbox_inches": "tight" if tight else None, "pad_inches": 0.025,
          "facecolor": "white"}
    fig.savefig(out.with_suffix(".svg"), format="svg", **kw)
    fig.savefig(out.with_suffix(".pdf"), format="pdf", **kw)
    fig.savefig(out.with_suffix(".png"), format="png", dpi=600, **kw)
    plt.close(fig)


def make_overall_architecture():
    thumb = Image.open(SOURCE_THUMB).convert("RGB")
    thumb.thumbnail((420, 236), Image.Resampling.LANCZOS)
    thumb_path = FRAME_DIR / "architecture_gp6_real_frame.png"
    thumb.save(thumb_path, dpi=(300, 300), optimize=True)
    fig, ax = base_figure("overall", (7.2, 4.25), (0, 20.6), (0, 10.7))
    ax.text(0.35, 10.38, "PACE-Net · full-input architecture", color=COL["ink"],
            fontsize=10, weight="bold", va="top")
    ax.text(20.25, 10.37, "Selected: SAGE + MASC + SATIE · shared self-attention Q/K/V/O",
            color=COL["muted"], fontsize=5.0, ha="right", va="top")

    # Inputs are grouped by modality, then projected to their model dimensions.
    inputs = [(8.65, "Observed boxes", r"$X_{obs}:15\times4$", COL["traj"]),
              (7.58, "Ego speed", r"$v:15\times1$", COL["speed"]),
              (6.51, "Ego optical flow", r"$F_{ego}:28\times64$", COL["ego"]),
              (5.44, "Pedestrian flow", r"$F_{ped}:28\times9$", COL["ped"])]
    embeds = [(8.65, "Box embed", r"$15\times32$", COL["traj"]),
              (7.58, "Speed embed", r"$15\times32$", COL["speed"]),
              (6.51, "Flow embed", r"$28\times32$", COL["ego"]),
              (5.44, "Flow embed", r"$28\times32$", COL["ped"])]
    for y, title, shape, color in inputs:
        card(ax, 0.35, y, 2.42, 0.82, title, shape, "#F8FBFD", edge=color,
             title_size=5.0, body_size=4.8)
    for y, title, shape, color in embeds:
        card(ax, 3.18, y, 1.65, 0.82, title, shape, "#FFFFFF", edge=color,
             title_size=4.8, body_size=4.6)
        arrow(ax, (2.80, y+0.41), (3.15, y+0.41), color, lw=0.8, mutation=6)

    # Only boxes and speed enter the three-layer trajectory encoder.
    rounded(ax, 5.05, 7.27, 3.17, 2.67, "#F2F7FB", COL["traj"], 0.9, 0.14)
    ax.text(6.64, 9.65, "Trajectory encoder · 3 layers", ha="center",
            color=COL["ink"], fontsize=5.2, weight="bold")
    for i, y in enumerate((8.86, 8.18, 7.50), 1):
        card(ax, 5.36, y, 2.55, 0.48, f"Encoder layer {i}", "shared self-attention",
             "#FFFFFF", edge="#B8CBD9", title_size=5.9, body_size=5.3)
    arrow(ax, (4.86, 9.06), (5.02, 9.06), COL["traj"], lw=0.9, mutation=6)
    arrow(ax, (4.86, 7.99), (5.02, 7.99), COL["speed"], lw=0.9, mutation=6)

    card(ax, 8.62, 8.03, 2.30, 1.18, "Trajectory memory",
         r"$M_{traj}:15\times32$", "#F4F8FC", edge=COL["traj"],
         title_size=5.6, body_size=5.2)
    arrow(ax, (8.25, 8.60), (8.59, 8.60), COL["traj"], lw=0.9, mutation=6)

    # Both flow streams bypass the encoder and enter separate decoder sources.
    elbow(ax, [(4.86, 6.92), (5.05, 6.92), (5.05, 6.10),
               (11.62, 6.10), (11.62, 7.05), (12.00, 7.05)],
          COL["ego"], lw=0.85, ls="--", mutation=6)
    elbow(ax, [(4.86, 5.85), (5.30, 5.85), (5.30, 5.80),
               (11.35, 5.80), (11.35, 6.07), (12.00, 6.07)],
          COL["ped"], lw=0.85, ls="--", mutation=6)
    ax.text(8.15, 6.55, "Flow embeddings bypass encoder",
            ha="center", va="center", fontsize=4.8, color=COL["muted"])

    # Selected SAGE gate and MASC memory augmentation.
    card(ax, 2.75, 2.47, 2.55, 1.10, "Native attributes",
         "5 static labels\n15-token occlusion", "#F8F5FB", edge=COL["context"],
         title_size=5.4, body_size=4.5)
    card(ax, 5.58, 2.47, 2.45, 1.10, "Context encoder",
         r"$96\to32\to32$"+"\n"+r"$c\in\mathbb{R}^{32}$", "#F8F5FB", edge=COL["context"],
         title_size=5.3, body_size=4.5)
    arrow(ax, (5.33, 3.02), (5.55, 3.02), COL["context"], lw=0.8, mutation=6)
    card(ax, 8.29, 2.47, 2.36, 1.10, "SAGE gate",
         r"input $[c;x_T]$"+"\n"+r"hard $g\in\{0,1\}$", "#FBF5F2", edge=COL["gate"],
         title_size=5.3, body_size=4.4)
    arrow(ax, (8.06, 3.02), (8.26, 3.02), COL["context"], lw=0.8, mutation=6)
    elbow(ax, [(2.77, 9.06), (2.94, 9.06), (2.94, 4.03),
               (9.46, 4.03), (9.46, 3.60)],
          COL["traj"], lw=0.7, ls="--", mutation=5)
    ax.text(6.15, 4.16, "last observed box $x_T$ also conditions the gate",
            ha="center", va="bottom", fontsize=4.6, color=COL["traj"])
    card(ax, 10.91, 2.47, 2.60, 1.10, "MASC memory",
         r"$M=[M_{traj};gc]+m_L$"+"\n"+r"mask $[1^{15},g]$", "#F3F8F5", edge=COL["memory"],
         title_size=5.3, body_size=4.4)
    arrow(ax, (10.68, 3.02), (10.88, 3.02), COL["gate"], lw=0.8, mutation=6)
    elbow(ax, [(12.20, 3.60), (12.20, 6.84), (9.80, 6.84), (9.80, 8.00)],
          COL["memory"], lw=0.85, mutation=6)

    # Decoder sources share one query; the alternatives are shown within the block.
    rounded(ax, 12.30, 6.58, 3.45, 3.36, "#F4F7FA", COL["decoder"], 0.9, 0.14)
    ax.text(14.02, 9.65, "Three-layer multisource decoder", ha="center",
            color=COL["ink"], fontsize=6.9, weight="bold")
    for y, title, shape, color in [
        (8.72, "Memory attention", r"$M:16\times32$", COL["memory"]),
        (7.96, "Ego-flow attention", r"$F_{ego}:28\times32$", COL["ego"]),
        (7.20, "Ped-flow attention", r"$F_{ped}:28\times32$", COL["ped"]),
    ]:
        card(ax, 12.60, y, 2.83, 0.62, title, shape, "#FFFFFF", edge=color,
             title_size=5.7, body_size=5.0)
    ax.text(14.02, 6.64, "sum → FFN (dff=128); repeat ×3",
            ha="center", va="bottom", fontsize=4.7, color=COL["muted"])
    arrow(ax, (10.95, 8.62), (12.57, 9.00), COL["memory"], lw=0.9, mutation=6)
    # Join direct-flow paths at their dedicated decoder inputs.
    arrow(ax, (12.01, 7.05), (12.57, 8.27), COL["ego"], lw=0.8, mutation=6)
    arrow(ax, (12.01, 6.07), (12.57, 7.51), COL["ped"], lw=0.8, mutation=6)

    card(ax, 16.10, 8.03, 1.55, 1.20, "Residual", r"$\Delta Y:45\times4$",
         "#FBF7F1", edge=COL["residual"], title_size=5.3, body_size=5.0)
    arrow(ax, (15.79, 8.62), (16.07, 8.62), COL["decoder"], lw=0.9, mutation=6)
    card(ax, 17.96, 7.72, 2.28, 1.78, "Future boxes",
         r"$\hat Y=\Delta Y+\mathrm{repeat}(x_T)$"+"\n"+r"$45\times4$ · 1.5 s",
         "#F5F8FB", edge=COL["residual"], title_size=5.5, body_size=4.7)
    arrow(ax, (17.68, 8.62), (17.93, 8.62), COL["residual"], lw=0.9, mutation=6)

    # ROUTE is a separate alternative to SAGE+MASC, never a serial stage.
    card(ax, 14.05, 2.47, 4.55, 1.10, "ROUTE alternative",
         "selector: identity / additive / cross-attention\n"+r"$M_f$ replaces $M_{traj}$ as decoder memory",
         "#FCF8F1", edge=COL["route"], title_size=5.7, body_size=4.6, ls="--")
    elbow(ax, [(9.72, 8.00), (9.72, 4.30), (15.60, 4.30), (15.60, 3.60)],
          COL["route"], lw=0.75, ls="--", mutation=6)
    elbow(ax, [(7.92, 2.40), (7.92, 1.76), (14.50, 1.76), (14.50, 2.40)],
          COL["route"], lw=0.75, ls="--", mutation=6)
    elbow(ax, [(18.65, 3.00), (19.35, 3.00), (19.35, 5.55),
               (11.95, 5.55), (11.95, 8.25), (12.27, 8.25)],
          COL["route"], lw=0.75, ls="--", mutation=6)

    # Real local GP6 frame thumbnail, clearly marked as illustrative only.
    frame = mpimg.imread(thumb_path)
    ax.imshow(frame, extent=(0.35, 2.05, 0.52, 1.48), aspect="auto", zorder=1)
    ax.add_patch(Rectangle((0.35, 0.52), 1.70, 0.96, fill=False,
                           edgecolor=COL["rule"], linewidth=0.7, zorder=3))
    ax.text(1.20, 0.35, "Real GP6 frame; RGB is not a model input",
            ha="center", va="top", fontsize=4.8, color=COL["muted"])
    ax.text(19.95, 0.86, "Solid: selected SAGE+MASC path\nDashed: ROUTE alternative",
            ha="right", va="center", fontsize=5.1, color=COL["muted"],
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=COL["rule"], lw=0.5))
    save_triplet(fig, "pace_overall_architecture")


def make_context_encoder():
    fig, ax = base_figure("context", (7.0, 3.05), (0, 14), (0, 6))
    ax.text(0.25, 5.72, "Native scene-context encoder", fontsize=10, weight="bold", color=COL["ink"])
    labels = ["Intersection", "Signalisation", "Road type", "Location type", "Motion direction"]
    for i, label in enumerate(labels):
        y = 4.78 - i*0.70
        card(ax, 0.3, y, 2.0, 0.52, label, r"$s_k$ · 16-D embedding",
             "#F8F5FB", edge=COL["context"], title_size=6.5, body_size=5.4)
    card(ax, 0.3, 0.86, 2.0, 0.55, "Observed occlusion", r"$o_{1:15}$ · 4 states → 16-D",
         "#F8F5FB", edge=COL["context"], title_size=6.5, body_size=5.3)
    for y in (5.03, 4.33, 3.63, 2.93, 2.23, 1.13):
        ax.plot([2.3, 2.68], [y, 3.1], color=COL["context"], lw=0.65, alpha=0.75, zorder=1)
    card(ax, 2.72, 2.48, 1.63, 1.22, "Concatenate", r"$6\times16=96$",
         "#F8F5FB", edge=COL["context"], title_size=7.0, body_size=6.0)
    arrow(ax, (4.39, 3.09), (4.72, 3.09), COL["context"])
    card(ax, 4.76, 2.48, 2.05, 1.22, "LayerNorm + MLP", r"$96\to32\to32$ · GELU",
         "#F8F5FB", edge=COL["context"], title_size=7.0, body_size=5.8)
    arrow(ax, (6.85, 3.09), (7.2, 3.09), COL["context"])
    card(ax, 7.24, 2.48, 1.85, 1.22, "Global context", r"$c\in\mathbb{R}^{32}$",
         "#F8F5FB", edge=COL["context"], title_size=7.0, body_size=6.0)
    arrow(ax, (9.14, 3.09), (9.48, 3.09), COL["context"])
    card(ax, 9.52, 2.48, 2.02, 1.22, "SAGE / MASC", "one gated memory token",
         "#FBF5F2", edge=COL["gate"], title_size=7.0, body_size=5.7)
    # Optional ROUTE token branch.
    elbow(ax, [(3.52, 2.42), (3.52, 0.76), (6.65, 0.76), (6.65, 1.24)],
          COL["route"], lw=0.8, ls="--", mutation=7)
    card(ax, 6.8, 0.64, 2.88, 0.86, "ROUTE-only token branch", r"shared $16\to32$ projection → $C:6\times32$",
         "#FCF8F1", edge=COL["route"], title_size=6.7, body_size=5.4, ls="--")
    ax.text(10.02, 0.94, "Used by ROUTE variants;\nnot a direct image feature.",
            ha="left", va="center", fontsize=5.7, color=COL["muted"])
    save_triplet(fig, "module_context_encoder")


def make_route_fusion():
    fig, ax = base_figure("route", (7.0, 3.25), (0, 14), (0, 6.5))
    ax.text(0.25, 6.18, "ROUTE · adaptive context-memory fusion (alternative configuration)",
            fontsize=9.6, weight="bold", color=COL["ink"])
    card(ax, 0.25, 4.63, 2.0, 0.9, r"$M_{traj}$", r"$15\times32$",
         "#F3F7FB", edge=COL["traj"], title_size=8, body_size=6.5)
    card(ax, 0.25, 3.35, 2.0, 0.9, r"$c$ and $C$", r"$32$ and $6\times32$",
         "#F8F5FB", edge=COL["context"], title_size=8, body_size=6.3)
    card(ax, 0.25, 0.86, 2.0, 1.2, "ROUTE selector", r"$[\mathrm{mean}(M_{traj});c]$"+"\n"+r"$64\to32\to3$",
         "#FCF8F1", edge=COL["route"], title_size=7.4, body_size=6.0)
    ops = [
        (2.88, 4.76, "Identity", r"$O_1=M_{traj}$", COL["traj"]),
        (2.88, 3.43, "Additive broadcast", r"$O_2=LN(M_{traj}+1c^T)$", COL["context"]),
        (2.88, 1.82, "Cross-attention", r"$O_3=LN(Z+FFN(Z))$"+"\n"+r"$Z=LN(M_{traj}+MHA(M_{traj},C,C))$", COL["route"]),
    ]
    for x, y, title, body, color in ops:
        card(ax, x, y, 4.65, 1.0 if title != "Cross-attention" else 1.35,
             title, body, "#FFFFFF", edge=color, title_size=7.0, body_size=5.8)
    for y in (5.19, 3.86, 2.49):
        arrow(ax, (2.30, 5.05), (2.83, y), COL["route"], lw=0.75, mutation=6)
    arrow(ax, (2.30, 3.80), (2.82, 2.54), COL["context"], lw=0.7, mutation=6)
    elbow(ax, [(2.3, 1.45), (2.57, 1.45), (2.57, 3.0), (6.35, 3.0)],
          COL["route"], lw=0.75, ls="--", mutation=6)
    card(ax, 8.02, 3.07, 2.04, 1.03, r"One-hot weights", r"$w\in\{0,1\}^3$",
         "#FCF8F1", edge=COL["route"], title_size=7, body_size=6.1)
    arrow(ax, (7.58, 5.18), (8.02, 3.85), COL["route"], lw=0.7, mutation=6)
    arrow(ax, (7.58, 3.92), (8.02, 3.7), COL["route"], lw=0.7, mutation=6)
    arrow(ax, (7.58, 2.45), (8.02, 3.34), COL["route"], lw=0.7, mutation=6)
    card(ax, 10.7, 3.07, 2.25, 1.03, r"$M_f=\sum_iw_iO_i$", r"$15\times32$",
         "#F3F7FB", edge=COL["memory"], title_size=7.2, body_size=6)
    arrow(ax, (10.1, 3.58), (10.67, 3.58), COL["memory"], lw=0.9, mutation=7)
    card(ax, 8.02, 0.82, 4.94, 1.0, "Decoder reads fused memory", "replaces $M_{traj}$ in ROUTE variants",
         "#F3F7FB", edge=COL["decoder"], title_size=7.1, body_size=5.8)
    arrow(ax, (11.82, 3.03), (11.82, 1.86), COL["memory"], lw=0.9, mutation=7)
    save_triplet(fig, "module_route_fusion")


def make_sage_masc():
    fig, ax = base_figure("sagemasc", (7.0, 3.2), (0, 14), (0, 6))
    ax.text(0.25, 5.7, "SAGE admission gate and MASC memory augmentation",
            fontsize=9.6, weight="bold", color=COL["ink"])
    card(ax, 0.28, 3.68, 2.1, 1.03, r"Context $c$", r"$32$-D",
         "#F8F5FB", edge=COL["context"], title_size=7.5, body_size=6)
    card(ax, 0.28, 2.17, 2.1, 1.03, r"Last box $x_T$", r"$4$ values",
         "#F3F7FB", edge=COL["traj"], title_size=7.5, body_size=6)
    arrow(ax, (2.42, 4.18), (2.82, 3.68), COL["context"], lw=0.9, mutation=7)
    arrow(ax, (2.42, 2.68), (2.82, 3.26), COL["traj"], lw=0.9, mutation=7)
    card(ax, 2.86, 2.7, 2.48, 1.58, "Gate MLP", r"$36\to16\to2$ · 626 params"+"\n"+"train: hard Gumbel-ST; eval: argmax",
         "#FBF5F2", edge=COL["gate"], title_size=7.4, body_size=5.8)
    arrow(ax, (5.38, 3.5), (5.78, 3.5), COL["gate"], lw=0.9, mutation=7)
    card(ax, 5.83, 2.7, 1.63, 1.58, r"$g\in\{0,1\}$", r"$\tilde c=g c$",
         "#FBF5F2", edge=COL["gate"], title_size=8.2, body_size=6.2)
    card(ax, 7.95, 4.08, 2.1, 0.88, r"$M_{traj}$", r"$15\times32$",
         "#F3F7FB", edge=COL["traj"], title_size=7.5, body_size=6.0)
    card(ax, 7.95, 2.84, 2.1, 0.88, "Gated context token", r"$g c$ · $1\times32$",
         "#F8F5FB", edge=COL["context"], title_size=7.0, body_size=5.9)
    card(ax, 7.95, 1.6, 2.1, 0.88, r"Last speed token", r"$m_L$ · broadcast",
         "#FFF9EF", edge=COL["speed"], title_size=7.0, body_size=5.9)
    arrow(ax, (7.48, 3.5), (7.9, 3.27), COL["context"], lw=0.85, mutation=6)
    # Append and broadcast residual into memory.
    rounded(ax, 10.55, 2.3, 1.35, 2.6, "#F3F8F5", COL["memory"], 0.9, 0.12)
    ax.text(11.22, 4.63, "Append", ha="center", fontsize=7.2, weight="bold", color=COL["ink"])
    ax.text(11.22, 3.7, r"$[M_{traj};gc]$", ha="center", fontsize=7.1, color=COL["ink"])
    ax.text(11.22, 3.1, r"$+m_L$", ha="center", fontsize=7.0, color=COL["speed"])
    ax.text(11.22, 2.52, r"$M:16\times32$", ha="center", fontsize=6.6, color=COL["muted"])
    arrow(ax, (10.08, 4.5), (10.5, 4.22), COL["traj"], lw=0.8, mutation=6)
    arrow(ax, (10.08, 3.28), (10.5, 3.48), COL["context"], lw=0.8, mutation=6)
    arrow(ax, (10.08, 2.04), (10.5, 2.88), COL["speed"], lw=0.8, mutation=6)
    card(ax, 12.27, 3.35, 1.42, 1.15, "Source mask", r"$[1^{15},g]$",
         "#F5F8FB", edge=COL["decoder"], title_size=6.7, body_size=5.9)
    arrow(ax, (11.93, 3.62), (12.23, 3.82), COL["memory"], lw=0.8, mutation=6)
    save_triplet(fig, "module_sage_masc")


def make_satie():
    fig, ax = base_figure("satie", (7.0, 3.1), (0, 14), (0, 5.8))
    ax.text(0.25, 5.48, "SATIE · selective encoder self-attention sharing",
            fontsize=9.6, weight="bold", color=COL["ink"])
    row_y = [4.25, 3.08, 1.91]
    for idx, y in enumerate(row_y, 1):
        card(ax, 0.25, y, 1.2, 0.72, f"Layer {idx}", r"$x^{(l)},m^{(l)}$",
             "#F3F7FB", edge=COL["traj"], title_size=7.1, body_size=5.5)
        card(ax, 1.75, y, 2.05, 0.72, "LayerNorm +", "shared self-attention $SA^*$",
             "#EEF4F8", edge=COL["memory"], title_size=6.5, body_size=5.4)
        arrow(ax, (1.48, y+0.36), (1.72, y+0.36), COL["traj"], lw=0.75, mutation=6)
        card(ax, 4.12, y, 2.4, 0.72, "Independent per layer", "source-attn · cross-attn · FFNs · LN",
             "#FFFFFF", edge=COL["rule"], title_size=6.4, body_size=5.3)
        arrow(ax, (3.82, y+0.36), (4.09, y+0.36), COL["muted"], lw=0.75, mutation=6)
        card(ax, 6.85, y, 1.72, 0.72, f"Output layer {idx}", r"$x',m'$ streams",
             "#F8FAFC", edge=COL["rule"], title_size=6.5, body_size=5.4)
        arrow(ax, (6.55, y+0.36), (6.82, y+0.36), COL["muted"], lw=0.75, mutation=6)
    # Shared parameter callout and count evidence.
    rounded(ax, 9.18, 3.18, 2.8, 1.6, "#F3F8F5", COL["memory"], 0.9, 0.12)
    ax.text(10.58, 4.36, r"Shared $W_Q,W_K,W_V,W_O$", ha="center", fontsize=7.2, weight="bold", color=COL["ink"])
    ax.text(10.58, 3.85, r"one $32\to32$ self-attention module", ha="center", fontsize=6, color=COL["muted"])
    ax.text(10.58, 3.46, "4,224 parameters · used by all 3 layers", ha="center", fontsize=6, color=COL["muted"])
    ax.text(9.18, 2.52, "Independent self-attention: 12,672 params\nShared self-attention: 4,224 params (−8,448; −6.07% total model)",
            ha="left", va="center", fontsize=6, color=COL["ink"])
    ax.text(9.18, 1.38, "All three self-attention calls still execute: parameters fall; FLOPs do not.",
            ha="left", va="center", fontsize=5.8, color=COL["muted"])
    save_triplet(fig, "module_satie")


def make_encoder_layer():
    fig, ax = base_figure("encoder", (7.0, 3.45), (0, 14), (0, 6.5))
    ax.text(0.25, 6.15, "Dual-stream trajectory encoder · one layer operation",
            fontsize=9.4, weight="bold", color=COL["ink"])
    # Four sequential stages clarify which stream queries which memory.
    card(ax, 0.3, 4.58, 1.55, 0.86, "Trajectory stream", r"$x:15\times32$",
         "#F3F7FB", edge=COL["traj"], title_size=6.8, body_size=5.6)
    arrow(ax, (1.88, 5.01), (2.23, 5.01), COL["traj"], lw=0.8, mutation=6)
    card(ax, 2.27, 4.58, 2.18, 0.86, "Pre-LN + self-attention", r"shared $SA^*$ · $Q=K=V=x$",
         "#F3F8F5", edge=COL["memory"], title_size=6.7, body_size=5.5)
    arrow(ax, (4.48, 5.01), (4.8, 5.01), COL["traj"], lw=0.8, mutation=6)
    card(ax, 4.84, 4.58, 1.46, 0.86, "Residual add", r"$x'$",
         "#F3F7FB", edge=COL["traj"], title_size=6.6, body_size=5.6)
    arrow(ax, (6.33, 5.01), (6.66, 5.01), COL["traj"], lw=0.8, mutation=6)
    card(ax, 6.7, 4.58, 2.25, 0.86, "Cross-attention", r"$Q=x'$ · $K,V=m'$",
         "#F3F7FB", edge=COL["traj"], title_size=6.8, body_size=5.5)
    arrow(ax, (8.98, 5.01), (9.32, 5.01), COL["traj"], lw=0.8, mutation=6)
    card(ax, 9.36, 4.58, 1.45, 0.86, "Residual add", r"$x''$",
         "#F3F7FB", edge=COL["traj"], title_size=6.6, body_size=5.6)
    arrow(ax, (10.84, 5.01), (11.17, 5.01), COL["traj"], lw=0.8, mutation=6)
    card(ax, 11.21, 4.58, 2.28, 0.86, "Trajectory FFN + residual", r"$x^{(l)}:15\times32$",
         "#F3F7FB", edge=COL["traj"], title_size=6.5, body_size=5.4)

    # Speed stream reads updated trajectory via source attention.
    card(ax, 0.3, 2.55, 1.55, 0.86, "Speed stream", r"$m:15\times32$",
         "#FFF9EF", edge=COL["speed"], title_size=6.8, body_size=5.6)
    arrow(ax, (1.88, 2.98), (2.23, 2.98), COL["speed"], lw=0.8, mutation=6)
    card(ax, 2.27, 2.55, 2.18, 0.86, "Source-attention", r"$Q=m$ · $K,V=x'$",
         "#FFF9EF", edge=COL["speed"], title_size=6.8, body_size=5.5)
    arrow(ax, (4.48, 2.98), (4.8, 2.98), COL["speed"], lw=0.8, mutation=6)
    card(ax, 4.84, 2.55, 1.46, 0.86, "Residual add", r"$m'$",
         "#FFF9EF", edge=COL["speed"], title_size=6.6, body_size=5.6)
    arrow(ax, (6.33, 2.98), (6.66, 2.98), COL["speed"], lw=0.8, mutation=6)
    card(ax, 6.7, 2.55, 2.25, 0.86, "Speed FFN + residual", r"$m^{(l)}:15\times32$",
         "#FFF9EF", edge=COL["speed"], title_size=6.6, body_size=5.4)
    ax.plot([7.82, 7.82], [3.45, 4.5], color=COL["speed"], lw=0.8, linestyle="--")
    arrow(ax, (7.82, 4.48), (7.82, 4.55), COL["speed"], lw=0.8, ls="--", mutation=6)
    ax.plot([3.35, 3.35], [3.45, 4.5], color=COL["traj"], lw=0.75, linestyle="--")
    arrow(ax, (3.35, 4.48), (3.35, 4.55), COL["traj"], lw=0.75, ls="--", mutation=6)
    ax.text(3.35, 3.68, "$x'$ is the source", ha="center", fontsize=5.2, color=COL["muted"])
    ax.text(7.82, 3.68, "$m'$ is the key/value stream", ha="center", fontsize=5.2, color=COL["muted"])
    ax.text(0.32, 1.48, "Pre-layer normalisation and residual connections are used at attention/FFN sublayers. Source attention is speed→trajectory; cross-attention is trajectory→speed.",
            ha="left", fontsize=6.0, color=COL["muted"])
    ax.text(0.32, 0.92, "Across the 3 encoder layers only the self-attention Q/K/V/O weights are shared (SATIE); all other sublayers remain layer-specific.",
            ha="left", fontsize=6.0, color=COL["muted"])
    save_triplet(fig, "module_encoder_layer")


def make_decoder():
    fig, ax = base_figure("decoder", (7.0, 3.25), (0, 14), (0, 6.2))
    ax.text(0.25, 5.85, "Decoder layer · three parallel attention sources",
            fontsize=9.6, weight="bold", color=COL["ink"])
    card(ax, 0.3, 4.45, 1.65, 0.92, r"Query $Q^{(l)}$", r"$45\times32$",
         "#F3F7FB", edge=COL["decoder"], title_size=7.2, body_size=6.0)
    # Query feeds all three attention blocks.
    ys = [4.64, 3.34, 2.04]
    titles = ["Memory attention", "Ego-flow attention", "Pedestrian-flow attention"]
    keys = [r"M:16\times32", r"F_{ego}:28\times32", r"F_{ped}:28\times32"]
    cols = [COL["memory"], COL["ego"], COL["ped"]]
    for y, title, key, c in zip(ys, titles, keys, cols):
        card(ax, 2.45, y, 3.55, 0.74, title, rf"$Q=Q^{{(l)}}; K,V={key}$",
             "#FFFFFF", edge=c, title_size=6.8, body_size=5.7)
        arrow(ax, (2.02, 4.9), (2.41, y+0.37), COL["decoder"], lw=0.65, mutation=5)
    # Sums then feed-forward update.
    for y in (5.01, 3.71, 2.41):
        ax.plot([6.02, 6.46], [y, y], color=COL["muted"], lw=0.8)
    ax.plot([6.46, 6.46], [2.41, 5.01], color=COL["muted"], lw=0.8)
    ax.add_patch(Circle((6.46, 3.71), 0.18, facecolor="white", edgecolor=COL["decoder"], lw=0.8, zorder=5))
    ax.text(6.46, 3.71, "+", ha="center", va="center", fontsize=8, color=COL["ink"], zorder=6)
    arrow(ax, (6.65, 3.71), (7.0, 3.71), COL["decoder"], lw=0.85, mutation=6)
    card(ax, 7.03, 3.18, 1.7, 1.06, "FFN", r"$d_{ff}=128$",
         "#F3F7FB", edge=COL["decoder"], title_size=7.4, body_size=6.0)
    arrow(ax, (8.76, 3.71), (9.1, 3.71), COL["decoder"], lw=0.85, mutation=6)
    card(ax, 9.14, 3.18, 1.82, 1.06, r"$Q^{(l+1)}$", r"$45\times32$",
         "#F3F7FB", edge=COL["decoder"], title_size=7.4, body_size=6.0)
    ax.text(11.25, 4.18, "Repeat for 3 decoder layers", ha="left", fontsize=6.1,
            color=COL["muted"], weight="bold")
    ax.text(11.25, 3.65, "No decoder self-attention", ha="left", fontsize=6.0,
            color=COL["muted"])
    ax.text(11.25, 3.15, r"Final linear head: $\Delta Y\in R^{45\times4}$",
            ha="left", fontsize=6.0, color=COL["muted"])
    ax.text(11.25, 2.65, r"$\hat Y=\Delta Y+\mathrm{repeat}(x_T)$",
            ha="left", fontsize=6.0, color=COL["muted"])
    ax.text(0.35, 1.05, "Each attention branch reads the same query in parallel; the three outputs are summed before the FFN update.",
            ha="left", fontsize=6.1, color=COL["muted"])
    save_triplet(fig, "module_decoder_attention")


def make_experiment_results():
    models = [
        ("Constant position", COL["mtn"], [4696.976911, 4597.240027, 13682.455598], [0, 0, 0]),
        ("Constant velocity", COL["traj"], [1496.018040, 655.570860, 1948.649039], [0, 0, 0]),
        ("MTN", COL["mtn"], [3265.529449, 3033.020175, 6043.768731], [1159.103851, 1150.258903, 2520.717969]),
        ("PACE-Net no SATIE", COL["ego"], [4200.780387, 3969.733803, 7560.103792], [2124.625058, 2068.106094, 3110.172872]),
        ("PACE-Net selected", COL["pace"], [4221.712756, 3954.003750, 7330.911971], [2406.945424, 2384.442833, 3897.228204]),
        ("PACE-Net ROUTE", COL["route"], [5249.691266, 4951.514335, 8328.732830], [3392.133608, 3226.021836, 4278.945772]),
        ("ROUTE + SATIE", COL["context"], [4191.840883, 3921.489050, 7147.624957], [3167.570534, 2964.277347, 4536.314936]),
    ]
    metric_titles = ["MSE", "C-MSE", "CF-MSE"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.55), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.22, right=0.99, top=0.77, bottom=0.23, wspace=0.24)
    fig.suptitle("Original full-input GP6 test · 217 windows · one held-out video",
                 x=0.5, y=0.98, fontsize=10, weight="bold", color=COL["ink"])
    fig.text(0.5, 0.91, "Dots show MSE means; whiskers show ± sample SD over 10 seeds. Deterministic baselines have no seed spread.",
             ha="center", fontsize=6.6, color=COL["muted"])
    y = np.arange(len(models))[::-1]
    limits = [6000, 6200, 15500]
    for j, ax in enumerate(axs):
        for i, (name, color, means, sds) in enumerate(models):
            val, sd = means[j], sds[j]
            ax.errorbar(val, y[i], xerr=sd if sd else None, fmt="o", color=color,
                        markersize=4.2, capsize=2.4, elinewidth=1.0, markeredgewidth=0,
                        zorder=4)
        ax.set_title(metric_titles[j], color=COL["ink"], fontweight="bold", pad=7)
        ax.set_xlim(0, limits[j])
        ax.set_xlabel(r"px$^2$", color=COL["muted"], labelpad=3)
        ax.grid(axis="x", color="#E8EEF3", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(COL["rule"])
        ax.tick_params(axis="y", length=0)
        if j == 0:
            ax.set_yticks(y, [m[0] for m in models])
        else:
            ax.tick_params(labelleft=False)
    fig.text(0.5, 0.065,
             "Original GP6 centre metrics use coordinate-averaged error; do not pool with Phase 6B Euclidean-centre metrics.",
             ha="center", fontsize=6.1, color=COL["muted"])
    save_triplet(fig, "results_e1_metrics")


def load_e1_qualitative():
    chosen = [
        ("Random", "gp_set_0006/gp_set_0006_vid_0003/gp_6933/01415/01474"),
        ("Largest improvement vs MTN", "gp_set_0006/gp_set_0006_vid_0003/gp_6966/02675/02734"),
        ("Largest degradation vs MTN", "gp_set_0006/gp_set_0006_vid_0003/gp_6959/02450/02509"),
        ("High-error, gate-closed diagnostic", "gp_set_0006/gp_set_0006_vid_0003/gp_6933/01205/01264"),
    ]
    with FLOW_SPLIT.open("rb") as f:
        split = pickle.load(f)
    samples = split["test"]
    id_to_sample = {s["id"]: s for s in samples}
    id_to_index = {s["id"]: i for i, s in enumerate(samples)}
    if len(id_to_sample) != len(samples):
        raise AssertionError("Duplicate sample IDs in frozen GP6 test split.")
    pace_dir = E1_RUNS / "pace_net_sage_plus_masc_plus_satie" / "20260928"
    mtn_dir = E1_RUNS / "mtn_baseline" / "20260928"
    pace_npz = np.load(pace_dir / "predictions.npz", allow_pickle=False)
    mtn_npz = np.load(mtn_dir / "predictions.npz", allow_pickle=False)
    with (pace_dir / "per_sample.csv").open(newline="", encoding="utf-8") as f:
        pace_rows = list(csv.DictReader(f))
    with (mtn_dir / "per_sample.csv").open(newline="", encoding="utf-8") as f:
        mtn_rows = list(csv.DictReader(f))
    with SELECTION_CSV.open(newline="", encoding="utf-8-sig") as f:
        selection_rows = {r["sample_id"]: r for r in csv.DictReader(f)}
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open local source video {VIDEO}")
    items = []
    try:
        for group, sid in chosen:
            if sid not in id_to_sample or sid not in selection_rows:
                raise KeyError(f"Selection not found in frozen test artifacts: {sid}")
            sample = id_to_sample[sid]
            indices = [i for i, r in enumerate(pace_rows) if r["sample_id"] == sid]
            mtn_indices = [i for i, r in enumerate(mtn_rows) if r["sample_id"] == sid]
            if len(indices) != 1 or len(mtn_indices) != 1 or indices[0] != mtn_indices[0]:
                raise AssertionError(f"Prediction index mismatch for {sid}")
            idx = indices[0]
            if idx != id_to_index[sid]:
                raise AssertionError(f"Saved output order differs from frozen split for {sid}")
            targets = np.asarray(pace_npz["targets"][idx], dtype=np.float64)
            pred = np.asarray(pace_npz["predictions"][idx], dtype=np.float64)
            mtn_pred = np.asarray(mtn_npz["predictions"][idx], dtype=np.float64)
            if not np.allclose(targets, np.asarray(mtn_npz["targets"][idx]), atol=1e-5):
                raise AssertionError(f"Target mismatch between saved models for {sid}")
            if not np.allclose(targets, np.asarray(sample["bbox"])[15:], atol=0.15):
                raise AssertionError(f"Target array disagrees with saved annotation window for {sid}")
            pace_mse = float(np.mean((pred-targets)**2))
            mtn_mse = float(np.mean((mtn_pred-targets)**2))
            if not np.isclose(pace_mse, float(pace_rows[idx]["mse"]), rtol=0, atol=0.02):
                raise AssertionError(f"PACE MSE mismatch for {sid}")
            frame_idx = int(sample["frames"][14])
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Could not decode selected frame {frame_idx} for {sid}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            obs = np.asarray(sample["bbox"][:15], dtype=np.float64)
            items.append({"group": group, "sid": sid, "sample": sample,
                          "idx": idx, "frame_idx": frame_idx, "frame": rgb,
                          "observed": obs, "target": targets, "prediction": pred,
                          "mtn_prediction": mtn_pred, "pace_mse": pace_mse,
                          "mtn_mse": mtn_mse,
                          "pace_gate": float(pace_npz["gate"][idx]),
                          "selection": selection_rows[sid]})
    finally:
        cap.release()
    return items


def crop_frame(frame, box, output):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = np.asarray(box).tolist()
    bw, bh = max(abs(x2-x1), 1), max(abs(y2-y1), 1)
    cw = max(320, int(max(bw*5.0, bh*5.0*16/9)))
    ch = int(round(cw*9/16))
    cx, cy = (x1+x2)/2, (y1+y2)/2
    left = int(round(cx-cw/2)); top = int(round(cy-ch/2))
    left = min(max(left, 0), max(0, w-cw)); top = min(max(top, 0), max(0, h-ch))
    right, bottom = min(w, left+cw), min(h, top+ch)
    crop = Image.fromarray(frame[top:bottom, left:right])
    draw = ImageDraw.Draw(crop)
    rect = (x1-left, y1-top, x2-left, y2-top)
    draw.rectangle(rect, outline=(210, 73, 61), width=3)
    crop = crop.resize((640, 360), Image.Resampling.LANCZOS)
    crop.save(output, format="PNG", dpi=(300, 300), optimize=True)
    return np.asarray(crop), (left, top, right, bottom)


def make_qualitative_figure():
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    items = load_e1_qualitative()
    for n, item in enumerate(items, 1):
        crop_frame(item["frame"], item["observed"][-1], FRAME_DIR / f"qual_gp6_panel_{n}.png")

    def centers(boxes):
        boxes = np.asarray(boxes, dtype=float)
        return (boxes[:, :2] + boxes[:, 2:4]) / 2

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), facecolor="white")
    fig.subplots_adjust(left=0.045, right=0.99, top=0.89, bottom=0.14,
                        hspace=0.38, wspace=0.13)
    fig.suptitle("Saved PACE-Net forecasts over real GP6 frames",
                 fontsize=9.5, weight="bold", color=COL["ink"], y=0.975)
    fig.text(0.5, 0.925,
             "Frozen E1 seed 20260928 · last observed frame with saved 45-step trajectories overlaid",
             ha="center", fontsize=6.0, color=COL["muted"])
    handles = labels = None
    for ax, item in zip(axs.flat, items):
        obs = centers(item["observed"])
        gt = centers(item["target"])
        pred = centers(item["prediction"])
        points = np.concatenate([obs, gt, pred], axis=0)
        inside = points[(points[:, 0] >= 0) & (points[:, 0] <= 1920) &
                        (points[:, 1] >= 0) & (points[:, 1] <= 1080)]
        if len(inside) == 0:
            raise ValueError(f"No on-frame trajectory points for {item['sid']}")
        lo, hi = inside.min(axis=0), inside.max(axis=0)
        span = np.maximum(hi - lo, 80.0)
        margin = max(70.0, 0.42 * float(span.max()))
        crop_w = max(420.0, float(hi[0]-lo[0]) + 2*margin,
                     (float(hi[1]-lo[1]) + 2*margin) * 16/9)
        crop_w = min(crop_w, 1920.0)
        crop_h = crop_w * 9/16
        cx, cy = (lo[0]+hi[0])/2, (lo[1]+hi[1])/2
        left = int(np.clip(round(cx-crop_w/2), 0, 1920-round(crop_w)))
        top = int(np.clip(round(cy-crop_h/2), 0, 1080-round(crop_h)))
        right, bottom = left+round(crop_w), top+round(crop_h)
        ax.imshow(item["frame"][top:bottom, left:right],
                  extent=(left, right, bottom, top), origin="upper", zorder=0)
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
        ax.set_aspect("equal", adjustable="box")
        ax.set_box_aspect(9/16)
        ax.plot(obs[:, 0], obs[:, 1], color=COL["traj"], lw=1.15,
                marker="o", markersize=1.7, label="Observed (15)", zorder=3)
        ax.plot(gt[:, 0], gt[:, 1], color=COL["gt"], lw=1.15,
                marker=".", markersize=2.0, label="Ground truth future (45)", zorder=4)
        ax.plot(pred[:, 0], pred[:, 1], color=COL["pace"], lw=1.1,
                linestyle=(0, (3, 1.4)), marker="s", markevery=[-1], markersize=2.3,
                label="PACE-Net prediction (45)", zorder=5)
        x1, y1, x2, y2 = np.asarray(item["observed"][-1], dtype=float)
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                               edgecolor="#D2493D", linewidth=0.7, zorder=6))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("white")
            spine.set_linewidth(0.8)
        sid = item["sid"].split("/")[-2] + "/" + item["sid"].split("/")[-1]
        ax.set_title(f"{item['group']} · {sid} · gate={int(item['pace_gate'])}",
                     fontsize=5.9, weight="bold", color=COL["ink"], pad=3)
        delta = item["pace_mse"] - item["mtn_mse"]
        foot = f"PACE MSE {item['pace_mse']:,.0f} · MTN {item['mtn_mse']:,.0f} · Δ {delta:+,.0f} px²"
        ax.text(0.02, 0.025, foot, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=4.7, color=COL["ink"],
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=COL["rule"], alpha=0.92, lw=0.4),
                zorder=8)
        if np.any((pred[:, 0] < 0) | (pred[:, 0] > 1920) |
                  (pred[:, 1] < 0) | (pred[:, 1] > 1080)):
            ax.text(0.98, 0.025, "prediction exits frame", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=4.5, color=COL["pace"],
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=COL["rule"], alpha=0.92, lw=0.4),
                    zorder=8)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.065), fontsize=5.8,
               handlelength=1.8, columnspacing=1.4)
    fig.text(0.5, 0.015,
             "Real last-observed GP6 frames; future ground truth and predictions are coordinate overlays. Outcome-selected cases are illustrative, not representative.",
             ha="center", fontsize=4.8, color=COL["muted"])
    save_triplet(fig, "qualitative_e1_4panels")
    return items
def make_phase6b_video_plot():
    with PHASE6B_VIDEO.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    videos = sorted({r["video_id"] if "video_id" in r else r.get("video", "") for r in rows})
    model_key = "model_id" if rows and "model_id" in rows[0] else "model"
    video_key = "video_id" if rows and "video_id" in rows[0] else "video"
    metric_key = "mse" if rows and "mse" in rows[0] else "mse_mean"
    model_ids = ["AO-0", "AO-1", "AO-2", "AO-3", "AO-RIDGE", "AO-CP"]
    model_colors = {"AO-0": COL["ao0"], "AO-1": COL["ao1"], "AO-2": COL["ao2"],
                    "AO-3": COL["ao3"], "AO-RIDGE": COL["ridge"], "AO-CP": COL["aocp"]}
    # Average saved run-level per-video errors; this does not rerun evaluation.
    vals = {m: {v: [] for v in videos} for m in model_ids}
    for r in rows:
        m, v = r[model_key], r[video_key]
        if m in vals and v in vals[m]: vals[m][v].append(float(r[metric_key]))
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.35), sharex=True, sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.19, hspace=0.36, wspace=0.18)
    fig.suptitle("Phase 6B · per-video official-test MSE", fontsize=10, weight="bold", color=COL["ink"], y=0.98)
    fig.text(0.5, 0.93, "Saved per-video errors averaged over available runs · 13 videos · log y-axis",
             ha="center", fontsize=6.3, color=COL["muted"])
    x = np.arange(len(videos))
    xticks = [v.replace("gp_set_", "GP").replace("_vid_", "-V") for v in videos]
    for ax, m in zip(axs.flat, model_ids):
        yy = [np.mean(vals[m][v]) if vals[m][v] else np.nan for v in videos]
        ax.scatter(x, yy, s=13, color=model_colors[m], edgecolors="white", linewidths=0.45, zorder=3)
        if np.isfinite(yy).any():
            mean = float(np.nanmean(yy))
            ax.axhline(mean, color=model_colors[m], lw=0.75, linestyle=(0, (3, 2)), alpha=0.8)
        ax.set_yscale("log"); ax.grid(axis="y", color="#E7EDF2", lw=0.55, which="major")
        ax.set_title(m, color=model_colors[m], fontsize=7.2, weight="bold", pad=3)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(COL["rule"]); ax.spines["bottom"].set_color(COL["rule"])
        ax.tick_params(axis="y", labelsize=5.3, colors=COL["muted"], length=2)
        ax.tick_params(axis="x", labelsize=4.8, labelrotation=45, colors=COL["muted"], pad=0.5, length=2)
        ax.set_xticks(x, xticks, rotation=45, ha="right")
    for ax in axs[:, 0]: ax.set_ylabel("MSE (px², log scale)", fontsize=5.8, color=COL["muted"])
    fig.text(0.5, 0.045, "Dashed line = equal-video mean. Values describe these 13 videos; they do not imply cross-video population generalization.",
             ha="center", fontsize=5.5, color=COL["muted"])
    save_triplet(fig, "phase6b_per_video_mse")


def craft_summary_data():
    def read_csv(path):
        with path.open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    assoc = read_csv(CRAFT_DIR / "MOTION_ASSOCIATIONS.csv")
    sobol = read_csv(CRAFT_DIR / "SOBOL_IMPORTANCE.csv")
    fidelity = read_csv(CRAFT_DIR / "FIDELITY_AUC_SUMMARY.csv")
    return assoc, sobol, fidelity


def make_craft_summary():
    assoc, sobol, fidelity = craft_summary_data()
    fig = plt.figure(figsize=(7.2, 4.9), facecolor="white")
    fig.suptitle("CRAFT-inspired trajectory concept analysis · AO-3 development data",
                 fontsize=9.7, weight="bold", color=COL["ink"], y=0.985)
    fig.text(0.5, 0.925, "Frozen seed 20260928 · exploratory adaptation · numeric factors only",
             ha="center", fontsize=6.2, color=COL["muted"])
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.99, top=0.89, bottom=0.22,
                          hspace=0.37, wspace=0.28, height_ratios=[0.94, 1.15])

    # (a) Workflow and actual reconstruction statistics.
    ax = fig.add_subplot(gs[0, :2]); ax.set_axis_off(); ax.set_xlim(0, 12); ax.set_ylim(0, 4.3)
    ax.set_title("(a) Activation factorization", loc="left", fontsize=7.4, color=COL["ink"], pad=3, weight="bold")
    card(ax, 0.1, 2.1, 2.45, 1.2, "ReLU FFN activations", r"$988\times15\times128$ train"+"\n"+r"$432\times15\times128$ GP7",
         "#F3F7FB", edge=COL["traj"], title_size=5.8, body_size=5.4)
    arrow(ax, (2.61, 2.7), (3.1, 2.7), COL["traj"], lw=0.8, mutation=6)
    card(ax, 3.15, 2.1, 2.55, 1.2, "Rank-4 NMF", r"$X_{tok}\approx C B$"+"\n"+r"$B:4\times128$",
         "#F8F5FB", edge=COL["context"], title_size=5.8, body_size=5.4)
    arrow(ax, (5.76, 2.7), (6.23, 2.7), COL["context"], lw=0.8, mutation=6)
    card(ax, 6.28, 2.1, 2.5, 1.2, "Fixed-basis NNLS", r"train $C:14{,}820\times4$"+"\n"+r"GP7 $C:6{,}480\times4$",
         "#F8F5FB", edge=COL["context"], title_size=5.8, body_size=5.2)
    ax.text(9.1, 3.05, "Train error 0.17575", fontsize=6.1, color=COL["ink"], weight="bold")
    ax.text(9.1, 2.63, "GP7 error 0.37124", fontsize=6.1, color=COL["ink"], weight="bold")
    ax.text(9.1, 2.21, "Zero baseline 1.00000", fontsize=5.8, color=COL["muted"])
    ax.text(9.1, 1.80, "Seed-match cosine 1.000", fontsize=5.8, color=COL["muted"])
    ax.text(0.15, 0.72, "Converged in 62 iterations. 32-window GP7 intervention: identity error 0; rank-4 relative output L2 error 0.002775.",
            fontsize=5.0, color=COL["muted"])

    # (b) Recursion status without invented child names.
    ax = fig.add_subplot(gs[0, 2]); ax.set_axis_off(); ax.set_xlim(0, 5); ax.set_ylim(0, 4.3)
    ax.set_title("(b) Recursive factorization", loc="left", fontsize=7.3, color=COL["ink"], pad=3, weight="bold")
    for i, y in enumerate([3.25, 2.58, 1.91, 1.24]):
        c = CONCEPT_COLORS[i]
        circ = Circle((0.7, y), 0.19, facecolor=c, edgecolor="white", lw=0.7)
        ax.add_patch(circ); ax.text(0.7, y, f"C{i+1}", color="white", ha="center", va="center", fontsize=5.2, weight="bold")
        if i == 0:
            rounded(ax, 1.15, y-0.22, 3.45, 0.44, "#FBF2EF", COL["gate"], 0.7, 0.08)
            ax.text(2.88, y, "Unsupported: 200-iteration cap in both fits", ha="center", va="center", fontsize=4.6, color=COL["ink"])
        else:
            rounded(ax, 1.15, y-0.22, 3.45, 0.44, "#F2F8F5", COL["memory"], 0.7, 0.08)
            ax.text(2.88, y, "Numeric child supported; labels withheld", ha="center", va="center", fontsize=4.6, color=COL["ink"])
    ax.text(0.2, 0.55, "Top-decile parent tokens → aligned earlier-layer FFN activations.", fontsize=4.7, color=COL["muted"])

    # (c) Actual Spearman heatmap with preregistered-association flags.
    ax = fig.add_subplot(gs[1, 0]); ax.set_title("(c) Motion associations · Spearman ρ", loc="left", fontsize=7.1, color=COL["ink"], pad=4, weight="bold")
    concepts = ["C1", "C2", "C3", "C4"]
    descriptors = ["Δx", "Δy", "velocity", "accel.", "turn", "box scale"]
    mat = np.zeros((4, 6)); sig = np.zeros((4, 6), dtype=bool)
    dmap = {"horizontal_displacement_px":0, "vertical_displacement_px":1,
            "mean_velocity_px_per_observed_step":2, "mean_acceleration_px_per_step2":3,
            "mean_direction_change_rad":4, "bbox_scale_cv":5}
    cmapt = {c:i for i,c in enumerate(concepts)}
    for r in assoc:
        i, j = cmapt[r["concept"]], dmap[r["descriptor"]]
        mat[i,j] = float(r["spearman_rho"]); sig[i,j] = str(r["association_flag"]).lower()=="true"
    ax.imshow(mat, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-0.55, vcenter=0, vmax=0.55), aspect="auto")
    ax.set_xticks(np.arange(6), descriptors, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(4), concepts)
    ax.tick_params(axis="both", labelsize=5.0, length=0, colors=COL["muted"])
    for i in range(4):
        for j in range(6):
            ax.text(j, i, f"{mat[i,j]:+.2f}" + ("*" if sig[i,j] else ""), ha="center", va="center",
                    fontsize=4.4, color="white" if abs(mat[i,j])>0.3 else COL["ink"])
    for s in ax.spines.values(): s.set_visible(False)

    # (d) Saved Sobol indices, explicitly relative to the reconstructed branch.
    ax = fig.add_subplot(gs[1, 1]); ax.set_title("(d) Sobol total-order indices · N=128", loc="left", fontsize=7.1, color=COL["ink"], pad=4, weight="bold")
    outputs = ["final x", "final y", "disp. norm", "CV correction"]
    okey = {"final_center_x":0,"final_center_y":1,"final_displacement_norm":2,"cv_correction_energy":3}
    matrix = np.zeros((4,4))
    for r in sobol:
        matrix[okey[r["output"]], int(r["concept"][1:])-1] = float(r["total_order_index"])
    x = np.arange(4); width=0.17
    for j in range(4):
        ax.bar(x+(j-1.5)*width, matrix[:,j], width=width, color=CONCEPT_COLORS[j], label=f"C{j+1}",
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(x, outputs, rotation=18, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Total-order index", fontsize=5.3, color=COL["muted"])
    ax.tick_params(labelsize=4.9, length=2, colors=COL["muted"])
    ax.grid(axis="y", color="#E7EDF2", lw=0.45); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(ncol=4, frameon=False, fontsize=4.7, loc="upper left", handlelength=0.8, columnspacing=0.65)

    # (e) Fidelity screen matrix, exact pass/fail status.
    ax = fig.add_subplot(gs[1, 2]); ax.set_title("(e) Fidelity screen · 7/8 pass", loc="left", fontsize=7.1, color=COL["ink"], pad=4, weight="bold")
    outnames=["final x", "final y", "displacement norm", "CV corr. energy"]
    mode_names=["insertion","deletion"]
    fdata={(r["output"],r["mode"]):str(r["predefined_screen_passed"]).lower()=="true" for r in fidelity}
    for i, out in enumerate(["final_center_x","final_center_y","final_displacement_norm","cv_correction_energy"]):
        ax.text(-0.05, i, outnames[i], ha="right", va="center", fontsize=5.0, color=COL["ink"])
        for j, mode in enumerate(mode_names):
            ok=fdata[(out,mode)]
            face="#EAF5EF" if ok else "#FAEBE7"
            edge=COL["memory"] if ok else COL["gate"]
            rounded(ax, j*1.15+0.15, i-0.27, 0.98, 0.54, face, edge, 0.65, 0.07)
            ax.text(j*1.15+0.64, i, "PASS" if ok else "FAIL", ha="center", va="center",
                    fontsize=5.1, weight="bold", color=edge)
    ax.set_xlim(0, 2.45); ax.set_ylim(3.55, -0.55)
    ax.set_xticks([0.64,1.79], mode_names, fontsize=5.1)
    ax.tick_params(axis="x", length=0, colors=COL["muted"]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    fig.text(0.5, 0.10, "* Association flag: |ρ| ≥ 0.30 and BH q < 0.05. Only final-displacement deletion failed; normalized AUCs are denominator-sensitive.",
             ha="center", fontsize=4.8, color=COL["muted"])
    fig.text(0.5, 0.035,
             "Exploratory AO-3 development analysis; numeric factors only. It is not a faithful CRAFT reproduction or a human-interpretability result.",
             ha="center", fontsize=5.4, color=COL["muted"])
    save_triplet(fig, "craft_explainability_summary")


def write_manifest(qual_items):
    rows=[]
    for p in sorted(FIG.glob("*.svg")):
        stem=p.stem
        png=p.with_suffix(".png"); pdf=p.with_suffix(".pdf")
        rows.append({"asset":stem,"editable_svg":p.name,"paper_pdf":pdf.name if pdf.exists() else "",
                     "paper_png":png.name if png.exists() else "","source":"vector-authored Matplotlib figure"})
    for i,item in enumerate(qual_items,1):
        rows.append({"asset":f"qualitative_frame_panel_{i}","editable_svg":"embedded in qualitative_e1_4panels.svg",
                     "paper_pdf":"qualitative_e1_4panels.pdf","paper_png":f"dataset_frames/qual_gp6_panel_{i}.png",
                     "source":f"{VIDEO} · frame {item['frame_idx']} · {item['sid']} · frozen E1 seed 20260928"})
    path=PROJECT/"reports"/"FIGURE_MANIFEST_v2.csv"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["asset","editable_svg","paper_pdf","paper_png","source"])
        writer.writeheader(); writer.writerows(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    if not VIDEO.is_file() or not FLOW_SPLIT.is_file():
        raise FileNotFoundError("Local video or frozen split artifact is missing; qualitative rendering stopped.")
    make_overall_architecture()
    make_context_encoder()
    make_route_fusion()
    make_sage_masc()
    make_satie()
    make_encoder_layer()
    make_decoder()
    make_experiment_results()
    items=make_qualitative_figure()
    make_phase6b_video_plot()
    make_craft_summary()
    write_manifest(items)
    print(f"Generated 10 SVG/PDF/PNG figure sets and {len(items)} real-frame qualitative panels.")
    print("No model inference or training was run; predictions were loaded from saved E1 NPZ artifacts.")


if __name__ == "__main__":
    main()
