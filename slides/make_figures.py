"""Slide-sized charts from the result JSONs, written to slides/figures/ (no typed numbers).

Usage (from the repo root): python -m slides.make_figures
Same palette and styling as analysis/figures.py, with larger type (18 pt at 100 px per inch on the slide, so
labels show at about 25 px) and fewer rows than the report figures.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from analysis import figures as F  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "slides", "figures")
FONT_PT = 18

MAIN_ROWS = [
    ("most_frequent", "Most frequent label"),
    ("image_lr", "Image LR (SigLIP)"),
    ("late_fusion_2a", "Late fusion, image + text"),
    ("qwen_2a", "Qwen, image + 1,500 chars"),
    ("qwen_image_only", "Qwen, image only"),
    ("sig_e4_fusion_global_asl", "E4, best trained model"),
    ("combo_qwen_best", "E9, Qwen + E4"),
]
ABLATION_ROWS = [
    ("sig_e1_text_only", "E1  text only"),
    ("sig_e2_vision_global", "E2  image only"),
    ("sig_e3_vision_region_gdino", "E3  image + regions"),
    ("sig_e4_fusion_global_asl", "E4  fusion, no regions"),
    ("sig_e5_late_fusion_asl", "E5  late fusion (expl.)"),
    ("sig_e6_fusion_gdino_bce", "E6  fusion + regions, BCE"),
    ("sig_e7_fusion_gdino_asl", "E7  fusion + regions, ASL"),
]
TEXT_ROWS = [("qwen_image_only", "Image\nonly"), ("qwen_2a_title", "Title"), ("qwen_2a", "Title +\n1,500 chars"),
             ("qwen_2a_fulltext", "Full\ntext"), ("qwen_2b", "+ gold\nframes (2b)")]
# EN_TRIAL_5 is a public trial example; one placard in the middle carries a profanity and is pixelated.
TRIAL_IMAGE = os.path.join(REPO, "data_official", "training-second-batch-oct", "EN", "raw-documents", "EN_TRIAL_5.png")
TRIAL_BLUR_BOX = (640, 265, 718, 322)


def _setup():
    plt.rcParams.update({"font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT,
                         "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT})


def _value_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(10, 0), textcoords="offset points", va="center", color=color)


def plot_main(final, out_path):
    """Test Micro F1 with 95% CI for a few models; the selected model is the only blue one."""
    best = final["selection"]["best_model"]
    references = {"most_frequent", "qwen_image_only", best}
    rows = [(n, label) for n, label in MAIN_ROWS if "test" in final["models"].get(n, {})][::-1]
    fig, ax = plt.subplots(figsize=(10.6, 6.2))
    for y, (name, _) in enumerate(rows):
        test = final["models"][name]["test"]
        chosen = name == best
        ax.hlines(y, *test["micro_ci95"], color=F.SERIES[0] if chosen else F.EMPHASIS_MUTED, linewidth=3)
        ax.plot(test["micro_mean"], y, "o", ms=13, color=F.SERIES[0] if chosen else F.INK_SECONDARY,
                mec=F.SURFACE, mew=2)
        if name in references:
            _value_label(ax, test["micro_ci95"][1], y, f"{test['micro_mean']:.3f}",
                         F.SERIES[0] if chosen else F.INK_SECONDARY)
    ax.set_yticks(range(len(rows)), [label for _, label in rows])
    ax.set_xlabel("Test Micro F1, 95% article-level bootstrap CI")
    ax.set_xlim(0, 0.7)
    F._style(ax)
    F._save(fig, out_path)


def plot_ablation(final, out_path):
    """Dev and test Micro F1 (mean ± std over seeds) for E1–E7."""
    rows = [(n, label) for n, label in ABLATION_ROWS if n in final["models"]][::-1]
    fig, ax = plt.subplots(figsize=(11, 6.4))
    for k, (split, offset) in enumerate((("dev", 0.17), ("test", -0.17))):
        points = [(y + offset, final["models"][n][split]) for y, (n, _) in enumerate(rows) if split in final["models"][n]]
        ax.errorbar([p["micro_mean"] for _, p in points], [y for y, _ in points],
                    xerr=[p["micro_std"] for _, p in points], fmt="o", ms=12, color=F.SERIES[k], mec=F.SURFACE,
                    mew=2, elinewidth=3, capsize=0, label=split)
    ax.set_yticks(range(len(rows)), [label for _, label in rows])
    ax.set_xlabel("Micro F1, mean ± std over 3 seeds")
    ax.set_xlim(0.2, 0.7)
    ax.legend(loc="lower right")
    F._style(ax)
    F._save(fig, out_path)


def plot_text_length(final, out_path):
    """Qwen Micro F1 as the prompt adds more of the article: dev points, test points with 95% CI."""
    present = [(n, label) for n, label in TEXT_ROWS if n in final["models"]]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    for k, (split, offset) in enumerate((("dev", -0.1), ("test", 0.1))):
        xs = np.arange(len(present)) + offset
        means = [final["models"][n][split]["micro_mean"] for n, _ in present]
        if split == "test":
            cis = [final["models"][n]["test"]["micro_ci95"] for n, _ in present]
            ax.vlines(xs, [c[0] for c in cis], [c[1] for c in cis], color=F.SERIES[1], linewidth=3)
        ax.plot(xs, means, "o", ms=13, color=F.SERIES[k], mec=F.SURFACE, mew=2, label=split)
    ax.set_xticks(range(len(present)), [label for _, label in present])
    ax.set_ylabel("Micro F1")
    ax.set_ylim(0, 0.7)
    ax.legend(loc="upper right", ncol=2)
    F._style(ax, "y")
    F._save(fig, out_path)


def plot_per_frame(final, out_path):
    """Test F1 per label for the selected model and Qwen image only; labels with gold test images only."""
    models = [final["selection"]["best_model"], "qwen_image_only"]
    names = {final["selection"]["best_model"]: "E9 (selected)", "qwen_image_only": "Qwen, image only"}
    labels = F.labels_to_plot(final, models)[::-1]
    support = final["models"][models[0]]["test"]["support"]
    fig, ax = plt.subplots(figsize=(11, 7.4))
    height = 0.4
    for k, name in enumerate(models):
        f1 = [final["models"][name]["test"]["per_label_f1"].get(label) or 0.0 for label in labels]
        ys = np.arange(len(labels)) + (0.5 - k) * height
        ax.barh(ys, f1, height=height, color=F.SERIES[k], edgecolor=F.SURFACE, linewidth=2, label=names[name])
    ax.set_yticks(range(len(labels)), [f"{F._short(label)} (n={support[label]})" for label in labels])
    ax.set_xlabel("Test F1 per label (n = gold test images)")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower right")
    F._style(ax)
    F._save(fig, out_path)


def trial_image(out_path):
    image = Image.open(TRIAL_IMAGE).convert("RGB")
    box = image.crop(TRIAL_BLUR_BOX)
    small = box.resize((max(1, box.width // 12), max(1, box.height // 12)))
    image.paste(small.resize(box.size, Image.NEAREST).filter(ImageFilter.GaussianBlur(2)), TRIAL_BLUR_BOX[:2])
    image.save(out_path, quality=90)


def main():
    with open(os.path.join(REPO, "results", "subtask2_final.json"), encoding="utf-8") as f:
        final = json.load(f)
    os.makedirs(OUT_DIR, exist_ok=True)
    _setup()
    plot_main(final, os.path.join(OUT_DIR, "main_results.png"))
    plot_ablation(final, os.path.join(OUT_DIR, "ablation.png"))
    plot_text_length(final, os.path.join(OUT_DIR, "text_length.png"))
    plot_per_frame(final, os.path.join(OUT_DIR, "per_frame.png"))
    if os.path.exists(TRIAL_IMAGE):
        trial_image(os.path.join(OUT_DIR, "trial5_hook.jpg"))
    print(f"Slide figures written to {OUT_DIR}")


if __name__ == "__main__":
    main()
