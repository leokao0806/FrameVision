import json
import os

from report.build_tables import ablation_table, build, main_table, per_label_table
from report.check_numbers import find_unbacked_numbers
from report.generate_report import column_widths, final_problems, image_width, strip_comments, zip_members

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "final_small.json")


def _final():
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)


def test_check_numbers_flags_typed_number():
    assert find_unbacked_numbers("Our model gets 0.512.", [{"x": 0.417}], set()) == ["0.512"]


def test_check_numbers_accepts_value_from_any_source():
    assert find_unbacked_numbers("Qwen 0.417, leakage 0.203.", [{"m": {"t": 0.4171}}, {"by_article": [0.2031]}], set()) == []


def test_check_numbers_accepts_negative_differences_and_the_allow_list():
    text = "The difference is −0.076 [−0.156, 0.020]; the old README said 0.4421."
    assert find_unbacked_numbers(text, [{"d": -0.0762, "ci": [-0.1556, 0.0199]}], {"0.4421"}) == []


def test_check_numbers_ignores_versions_and_html_comments():
    assert find_unbacked_numbers("PyTorch 2.11, scorer v1.05 <!-- old 0.999 -->", [], set()) == []


def test_build_tables_replaces_markers():
    out = build("Intro\n<!-- table:main -->\nMiddle\n<!-- table:ablation -->\nEnd\n", _final())
    assert "<!-- table:" not in out
    assert out.startswith("Intro\n| Model |")
    assert "0.417 [0.292, 0.553]" in out
    assert "**Qwen, title + full text (E12b)**" in out  # the model selected on dev is bold


def test_main_table_skips_models_without_test_and_lists_trained_best_only():
    table = main_table(_final())
    assert "E4:" not in table  # sig_e4 has dev results only
    # only the best trained model (sig_e7) joins the main table; sig_e2 stays in the ablation table
    assert "E7: fusion + Grounding DINO regions, ASL" in table and "E2:" not in table


def test_ablation_table_reports_mean_and_std_over_seeds():
    table = ablation_table(_final())
    assert "| E2: image only (global) | 0.410 ± 0.020 | 0.400 ± 0.015 [0.300, 0.510] |" in table


def test_ablation_table_lists_leos_sig_models_in_complexity_order():
    lines = [line for line in ablation_table(_final()).splitlines() if line.startswith("| E")]
    assert [line.split(" | ")[0] for line in lines] == [
        "| E2: image only (global)", "| E4: fusion, no regions, ASL", "| E7: fusion + Grounding DINO regions, ASL"]
    assert lines[1] == "| E4: fusion, no regions, ASL | 0.420 ± 0.000 | — |"


def test_ablation_table_without_trained_models_says_so():
    final = _final()
    final["models"] = {k: v for k, v in final["models"].items() if not k.startswith("sig_")}
    assert "No trained-model results yet" in ablation_table(final)


def test_every_number_in_the_tables_is_backed_by_the_results():
    final = _final()
    assert find_unbacked_numbers(main_table(final) + ablation_table(final), [final], set()) == []


def test_strip_comments_removes_multiline_html_comments():
    assert strip_comments("a\n<!--\nnote 0.9\n-->\nb\n") == "a\n\nb\n"


def test_final_problems_lists_placeholders_and_missing_figures(tmp_path):
    (tmp_path / "ok.png").write_bytes(b"png")
    md = "Text [[TBD: x]] and [[LEO: y]].\n![a](ok.png)\n![b](missing.png)\n"
    problems = final_problems(md, str(tmp_path))
    assert problems == ["2 placeholder(s) left: [[TBD: x]], [[LEO: y]]", "missing figure: missing.png"]


def test_zip_members_keep_sources_and_skip_caches_and_outputs(tmp_path):
    files = ["README.md", "requirements.txt", "src/a.py", "src/__pycache__/a.cpython-312.pyc",
             "predictions/subtask2/m/seed0/dev.tsv", "docs/notes/x.md", "results/final.json",
             "results/figures/main.png", "report/final_report.md", "report/FrameVision_Final_Report.pdf",
             "baselines/results/subtask1_metrics.json", "baselines/results/cache/feat.npy", "data/img.jpg"]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    assert sorted(zip_members(str(tmp_path))) == sorted([
        "README.md", "requirements.txt", "src/a.py", "predictions/subtask2/m/seed0/dev.tsv", "docs/notes/x.md",
        "results/final.json", "report/final_report.md", "baselines/results/subtask1_metrics.json"])


def _per_label_final():
    support = {"Political": 13, "Economic": 1, "None": 5}

    def model(f1):
        return {"test": {"per_label_f1": f1, "support": support}}

    return {"models": {
        "combo_qwen_best": model({"Political": 0.746, "Economic": 0.0, "None": 0.211}),
        "qwen_image_only": model({"Political": 0.727, "Economic": 0.0, "None": 0.0}),
        "sig_e4_fusion_global_asl": model({"Political": 0.721, "Economic": None, "None": 0.236}),
    }}


def test_per_label_table_lists_frames_with_enough_test_images_most_frequent_first():
    lines = per_label_table(_per_label_final()).splitlines()
    assert lines[2] == "| Political | 13 | 0.746 | 0.727 | 0.721 |"
    assert lines[3] == "| None | 5 | 0.211 | 0.000 | 0.236 |"
    assert len(lines) == 4  # Economic has a single test image and is left out


def test_build_fills_the_per_label_marker_only_when_it_is_present():
    assert "<!-- table:per_label -->" not in build("x <!-- table:per_label --> y", _per_label_final())
    assert build("no marker", {"models": {}}) == "no marker"


def test_image_width_reads_an_optional_width_from_the_alt_text():
    assert image_width("Main results|4.2") == 4.2
    assert image_width("Main results") == 5.6


def test_column_widths_keep_a_short_first_column_readable():
    widths = column_widths([["Part", "A" * 120, "B" * 150], ["Course test", "x", "y"]])
    assert abs(sum(widths) - 6.5) < 1e-9
    assert widths[0] >= 0.7  # two very long columns must not squeeze "Course test" into three lines
