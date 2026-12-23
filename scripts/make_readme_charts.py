"""Charts for the README (docs/assets/*.png), built from the CSV files in results/tables."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", ink2="#59636e", grid="#e4e7eb", soft="#a9c8ee",
                  series=["#2a78d6", "#eb6834", "#1baf7a"]),
    "dark": dict(bg="#0d1117", ink="#f0f6fc", ink2="#9198a1", grid="#262c36", soft="#28507f",
                 series=["#3987e5", "#d95926", "#199e70"]),
}

# Published R@1 (tables in the BLIP-2 and BEiT-3 papers); not measured in this repository.
PUBLISHED = {
    "flickr1k_v2_v4": (89.7, 90.3), "coco5k_v2_v4": (68.3, 67.2),
    "flickr1k_v2_v4_i2t": (97.6, 98.0), "coco5k_v2_v4_i2t": (85.4, 84.8),
}
V4 = "v4 (zero-shot protocol): + VLM Qwen2.5-VL-7B-Instruct"


def r1(name):
    with open(TABLES / f"{name}.csv", encoding="utf-8") as f:
        return {(r["group"], r["method"]): float(r["R@1"]) for r in csv.DictReader(f) if r["R@1"]}


def pick(rows, method, group=None):
    vals = [v for (g, m), v in rows.items() if m == method and (group is None or g == group)]
    assert vals and max(vals) - min(vals) < 1e-6, (method, vals)
    return vals[0]


def style(ax, t):
    ax.set_facecolor(t["bg"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=t["ink2"], labelsize=9.5)
    ax.set_axisbelow(True)


def save(fig, name, mode, t):
    fig.savefig(OUT / f"{name}-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


def head(fig, t, title, sub):
    fig.text(0.02, 0.955, title, fontsize=13, fontweight="bold", color=t["ink"], va="top")
    fig.text(0.02, 0.885, sub, fontsize=9.5, color=t["ink2"], va="top")


def stages(mode, t):
    s = "SigLIP2-SO400M"
    steps = [("Image vectors only", f"{s} image"), ("+ caption fusion", f"{s} early[multi]"),
             ("+ text-embedding channel", f"{s} hybrid (v1)"),
             ("+ regions, BLIP-2 ITC,\n4-encoder ensemble", "ensemble adaptive (v4)"),
             ("+ BLIP-2 reranking", "ensemble final -> rerank ITM"), ("+ 2nd reranker and VLM\n(final system)", V4)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.975, top=0.755, bottom=0.04, wspace=0.08)
    head(fig, t, "Text-to-image R@1 by pipeline stage", "First three rows: SigLIP 2 encoder. Higher is better.")
    for ax, name, title in zip(axes, ("flickr1k_v2_v4", "coco5k_v2_v4"), ("Flickr30k 1K", "MS-COCO 5K")):
        rows = r1(name)
        vals = [pick(rows, m) for _, m in steps]
        y = range(len(vals))
        ax.barh(y, vals, height=0.6, color=[t["soft"]] * (len(vals) - 1) + [t["series"][0]])
        for i, v in zip(y, vals):
            ax.text(v + 1.2, i, f"{v:.1f}", va="center", fontsize=10, color=t["ink"],
                    fontweight="bold" if i == len(vals) - 1 else "normal")
        ax.set_yticks(list(y), [a for a, _ in steps])
        ax.set_ylim(len(vals) - 0.5, -0.5)
        ax.set_xlim(0, 105)
        ax.set_xticks([])
        style(ax, t)
        ax.tick_params(axis="y", colors=t["ink"])
        ax.set_title(title, loc="left", fontsize=10.5, color=t["ink"], fontweight="bold")
    save(fig, "stages", mode, t)


def encoders(mode, t):
    names = [("CLIP ViT-B/32", "CLIP-B/32", "o"), ("CLIP ViT-L/14", "CLIP-L/14", "s"), ("SigLIP B/16", "SigLIP-B", "^")]
    labels = ["Image only", "Caption fusion", "+ text embeddings", "+ BLIP-2 rerank"]
    rows = r1("flickr1k_v2_v4")
    fig, ax = plt.subplots(figsize=(9, 3.9))
    fig.subplots_adjust(left=0.06, right=0.95, top=0.72, bottom=0.1)
    head(fig, t, "Reranking closes the gap between encoders", "Text-to-image R@1 on Flickr30k 1K, reranking the top 16 candidates. Axis starts at 55.")
    for (label, key, marker), c in zip(names, t["series"]):
        vals = [pick(rows, f"{key} image"), pick(rows, f"{key} early[multi]"), pick(rows, f"{key} hybrid (v1)"),
                pick(rows, f"{key} hybrid (v1) -> rerank ITM top-16 (v1 protocol)")]
        ax.plot(range(4), vals, color=c, lw=2, marker=marker, ms=8, mec=t["bg"], mew=1.5, label=label)
        ax.annotate(f"{vals[0]:.1f}", (0, vals[0]), (-9, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=10, color=t["ink"])
    last = [pick(rows, f"{k} hybrid (v1) -> rerank ITM top-16 (v1 protocol)") for _, k, _ in names]
    ax.annotate(f"{min(last):.1f}–{max(last):.1f}", (3, max(last)), (0, 10), textcoords="offset points", ha="center",
                fontsize=10, color=t["ink"], fontweight="bold")
    ax.set_xticks(range(4), labels)
    ax.set_xlim(-0.3, 3.25)
    ax.set_ylim(55, 93)
    ax.set_yticks([60, 70, 80, 90])
    ax.grid(axis="y", color=t["grid"], lw=0.8)
    style(ax, t)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, frameon=False, fontsize=9.5, handlelength=1.6)
    for x in leg.get_texts():
        x.set_color(t["ink"])
    save(fig, "encoders", mode, t)


def comparison(mode, t):
    panels = [("flickr1k_v2_v4", "Flickr30k\ntext → image"), ("coco5k_v2_v4", "COCO 5K\ntext → image"),
              ("flickr1k_v2_v4_i2t", "Flickr30k\nimage → text"), ("coco5k_v2_v4_i2t", "COCO 5K\nimage → text")]
    names = ["This project", "BLIP-2 (published)", "BEiT-3 (published)"]
    fig, axes = plt.subplots(1, 4, figsize=(9, 4), sharey=True)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.64, bottom=0.03, wspace=0.12)
    head(fig, t, "R@1 compared with published results",
         "Evaluation settings differ between systems; see the notes below the chart.")
    for ax, (name, title) in zip(axes, panels):
        vals = [pick(r1(name), V4), *PUBLISHED[name]]
        ax.bar(range(3), vals, width=0.72, color=t["series"])
        for i, v in enumerate(vals):
            ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=10, color=t["ink"],
                    fontweight="bold" if i == 0 else "normal")
        ax.set_ylim(0, 106)
        ax.set_xticks([])
        ax.set_yticks([])
        style(ax, t)
        ax.axhline(0, color=t["grid"], lw=1)
        ax.set_title(title, fontsize=10, color=t["ink"])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in t["series"]]
    leg = fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, 0.845), ncol=3, frameon=False, fontsize=9.5,
                     handlelength=1, handleheight=1)
    for x in leg.get_texts():
        x.set_color(t["ink"])
    save(fig, "comparison", mode, t)


if __name__ == "__main__":
    plt.rcParams["font.family"] = "DejaVu Sans"
    for mode, theme in THEMES.items():
        stages(mode, theme)
        encoders(mode, theme)
        comparison(mode, theme)
