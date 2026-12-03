"""Fill the table markers of report/final_report.md from results/subtask2_final.json.

Usage (from the repo root): python report/build_tables.py
Writes report/final_report.built.md. Markers: <!-- table:main -->, <!-- table:ablation --> and
<!-- table:per_label -->.
"""

import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from evaluation.run_eval import COMPLEXITY_ORDER, TRAINED_MODELS  # noqa: E402

MD_PATH = os.path.join(REPO, "report", "final_report.md")
BUILT_PATH = os.path.join(REPO, "report", "final_report.built.md")
FINAL_PATH = os.path.join(REPO, "results", "subtask2_final.json")

DISPLAY = {
    "most_frequent": "Most frequent label (Political)",
    "copy_text_frames_2b": "Copy gold text frames (2b)",
    "image_lr": "Image LR (SigLIP)",
    "text_lr": "Text LR (DeBERTa-v3)",
    "late_fusion_2a": "Late fusion, image + text (2a)",
    "late_fusion_2b": "Late fusion + gold frames (2b)",
    "qwen_image_only": "Qwen, image only",
    "qwen_image_only_v2": "Qwen, image only + None (E10)",
    "qwen_2a_title": "Qwen, title (E12a)",
    "qwen_2a": "Qwen, title + 1,500 chars (2a)",
    "qwen_2a_fulltext": "Qwen, title + full text (E12b)",
    "qwen_2b": "Qwen, + gold text frames (2b)",
    # Leo's numbering (README, reports/ablation_results_gdino_siglip.md), not the registered E1–E8
    "sig_e1_text_only": "E1: text only (SigLIP text)",
    "sig_e2_vision_global": "E2: image only (global)",
    "sig_e3_vision_region_gdino": "E3: image + Grounding DINO regions",
    "sig_e4_fusion_global_asl": "E4: fusion, no regions, ASL",
    "sig_e5_late_fusion_asl": "E5: late fusion, ASL",
    "sig_e6_fusion_gdino_bce": "E6: fusion + Grounding DINO regions, BCE",
    "sig_e7_fusion_gdino_asl": "E7: fusion + Grounding DINO regions, ASL",
    "combo_qwen_best": "E9: Qwen + best trained model",
    "combo_qwen_image_lr": "Qwen + Image LR",
}


def _is_trained(name):
    return name in TRAINED_MODELS


def _order(names):
    rank = {name: i for i, name in enumerate(COMPLEXITY_ORDER)}
    return sorted(names, key=lambda n: (rank.get(n, len(rank)), n))


def _mean(summary, multi):
    text = f"{summary['micro_mean']:.3f}"
    return f"{text} ± {summary['micro_std']:.3f}" if multi else text


def _test_cell(summary, multi):
    low, high = summary["micro_ci95"]
    return f"{_mean(summary, multi)} [{low:.3f}, {high:.3f}]"


def _name(name, final):
    label = DISPLAY.get(name, name)
    if name in final["selection"].get("exploratory_not_selectable", []):
        label += " (exploratory)"
    return f"**{label}**" if name == final["selection"].get("best_model") else label


def main_table(final):
    """Every model with test results except the trained ablations; the best trained model joins them."""
    best_trained = final["selection"].get("best_trained_model")
    names = [n for n, m in final["models"].items()
             if "test" in m and (not _is_trained(n) or n == best_trained)]
    rows = ["| Model | Dev Micro | Test Micro [95% CI] | Macro | Hamming loss |", "|---|---|---|---|---|"]
    for name in _order(names):
        model = final["models"][name]
        multi = len(model["seeds"]) > 1
        rows.append(f"| {_name(name, final)} | {_mean(model['dev'], multi)} | {_test_cell(model['test'], multi)} | "
                    f"{model['test']['macro_mean']:.3f} | {model['test']['hamming_mean']:.3f} |")
    return "\n".join(rows)


def ablation_table(final):
    """Trained models (run_eval.TRAINED_MODELS): mean ± std over seeds."""
    names = _order([n for n in final["models"] if _is_trained(n)])
    if not names:
        return "*No trained-model results yet.*"
    rows = ["| Model | Dev Micro (mean ± std) | Test Micro (mean ± std) [95% CI] |", "|---|---|---|"]
    for name in names:
        model = final["models"][name]
        test = _test_cell(model["test"], True) if "test" in model else "—"
        rows.append(f"| {_name(name, final)} | {_mean(model['dev'], True)} | {test} |")
    return "\n".join(rows)


PER_LABEL_MODELS = (("combo_qwen_best", "E9"), ("qwen_image_only", "Qwen, image only"),
                    ("sig_e4_fusion_global_asl", "E4"))
PER_LABEL_MIN_SUPPORT = 2


def per_label_table(final):
    """Test F1 per label (seed-averaged) for labels with at least PER_LABEL_MIN_SUPPORT test images."""
    tests = [final["models"][name]["test"] for name, _ in PER_LABEL_MODELS]
    support = tests[0]["support"]
    labels = sorted((lab for lab, n in support.items() if n >= PER_LABEL_MIN_SUPPORT), key=lambda lab: -support[lab])
    rows = ["| Frame | Test images | " + " | ".join(title for _, title in PER_LABEL_MODELS) + " |",
            "|---|---|" + "---|" * len(PER_LABEL_MODELS)]
    for lab in labels:
        cells = ["—" if t["per_label_f1"].get(lab) is None else f"{t['per_label_f1'][lab]:.3f}" for t in tests]
        rows.append(f"| {lab.replace('_', ' ')} | {support[lab]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


TABLES = (("<!-- table:main -->", main_table), ("<!-- table:ablation -->", ablation_table),
          ("<!-- table:per_label -->", per_label_table))


def build(md_text, final):
    for marker, table in TABLES:
        if marker in md_text:
            md_text = md_text.replace(marker, table(final))
    return md_text


def main():
    with open(MD_PATH, encoding="utf-8") as f:
        md_text = f.read()
    with open(FINAL_PATH, encoding="utf-8") as f:
        final = json.load(f)
    with open(BUILT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(build(md_text, final))
    print(f"Wrote {BUILT_PATH}")


if __name__ == "__main__":
    main()
