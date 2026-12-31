"""Manuscript infrastructure tests using synthetic scoring tables only."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
sys.path.insert(0, str(PAPER))
import build_references
import check_citations
import generate_results as gr

SCHEMA = json.loads("{\n \"F3_secondary_family.csv\": [\n  \"test\",\n  \"detail\",\n  \"estimate\",\n  \"p_value\",\n  \"bh_fdr_q\",\n  \"significant_q05\"\n ],\n \"T1_design_summary.csv\": [\n  \"component\",\n  \"detail\"\n ],\n \"T2_baseline_validation.csv\": [\n  \"model\",\n  \"n_rows\",\n  \"ql_1d_95_bps\",\n  \"fz0_1d_975\",\n  \"exc_1d_95_pct\",\n  \"kupiec_p\",\n  \"christoffersen_p\",\n  \"acerbi_z2\",\n  \"ql_1d_99_bps\",\n  \"ql_10d_95_bps\",\n  \"ql_10d_99_bps\",\n  \"fz0_10d_975\",\n  \"qlike_10d\",\n  \"vol_mse_10d\",\n  \"brier_dd10d\",\n  \"bss_dd10d\",\n  \"ece_dd10d\"\n ],\n \"T3_main_accuracy.csv\": [\n  \"method\",\n  \"ql_1d_95_norm\",\n  \"ql_1d_95_bps\",\n  \"ql_1d_99_bps\",\n  \"diff_vs_b6_pct\",\n  \"ci_low\",\n  \"ci_high\",\n  \"valid_only_diff_vs_b6_pct\",\n  \"fz0_1d_975\",\n  \"ql_10d_95_bps\",\n  \"ql_10d_99_bps\",\n  \"fz0_10d_975\",\n  \"qlike_10d\",\n  \"vol_mse_10d\",\n  \"exc_95_pct\",\n  \"kupiec_p\",\n  \"imputed_pct\"\n ],\n \"T4_dm_iut_mcs.csv\": [\n  \"comparison\",\n  \"family\",\n  \"mean_diff_pct\",\n  \"se_nw_pct\",\n  \"dm_t\",\n  \"raw_p\",\n  \"adj_p\",\n  \"ci95_low_pct\",\n  \"ci95_high_pct\",\n  \"ci90_low_pct\",\n  \"ci90_high_pct\",\n  \"tost_p\",\n  \"tost_pass\",\n  \"verdict\",\n  \"mcs_90\",\n  \"mcs_75\",\n  \"p_one_sided\",\n  \"mcs_p\"\n ],\n \"T5_leakage_did.csv\": [\n  \"model\",\n  \"system\",\n  \"A_pre_named\",\n  \"A_pre_anon\",\n  \"A_post_named\",\n  \"A_post_anon\",\n  \"DiD_time\",\n  \"ci_low\",\n  \"ci_high\",\n  \"DiD_time_p\",\n  \"DiD_anon_pre\",\n  \"DiD_anon_pre_ci_low\",\n  \"DiD_anon_pre_ci_high\",\n  \"DiD_anon_post\",\n  \"DiD_anon_post_ci_low\",\n  \"DiD_anon_post_ci_high\",\n  \"DiD_double\",\n  \"DiD_double_ci_low\",\n  \"DiD_double_ci_high\",\n  \"DiD_double_p\",\n  \"mem_pre_pct\",\n  \"mem_post_pct\",\n  \"anon_id_pct\",\n  \"anon_id_ticker_named_pct\",\n  \"anon_id_ticker_correct_pct\",\n  \"anon_id_threshold\",\n  \"residual_fingerprint_flag\",\n  \"self_reported_recall_pre_pct\",\n  \"self_reported_recall_post_pct\",\n  \"memorization_probe_definition\"\n ],\n \"T6_calibration_weights_grounding.csv\": [\n  \"method\",\n  \"brier_dd10d\",\n  \"bss_dd10d\",\n  \"bss_ci_low\",\n  \"bss_ci_high\",\n  \"bss_p_boot\",\n  \"ece_dd10d\",\n  \"kupiec_p\",\n  \"christoffersen_p\",\n  \"acerbi_z2\",\n  \"mean_effective_n\",\n  \"mean_entropy\",\n  \"mean_max_weight\",\n  \"mean_l1_turnover\",\n  \"spearman_vs_b9\",\n  \"spearman_vs_b8\",\n  \"m2_revise_rate_pct\",\n  \"m2_revise_nochange_n\",\n  \"m2_revise_nochange_pct_of_revisions\",\n  \"m2_mean_l1_vs_m1\",\n  \"strict_sum_compliance_pct\",\n  \"raw_sum_outside_08_12_pct\",\n  \"grounding_0contra_pct\",\n  \"grounding_cites_ge2_pct\",\n  \"share_B1\",\n  \"share_B2a\",\n  \"share_B2b\",\n  \"share_B3\",\n  \"share_B4a\",\n  \"share_B4b\",\n  \"share_B5\",\n  \"share_B_HAR\",\n  \"share_B7_QR\"\n ],\n \"T7_stability_stress.csv\": [\n  \"model\",\n  \"system\",\n  \"n_repeat_cells\",\n  \"median_repeat_l1\",\n  \"median_repeat_l1_halved\",\n  \"median_var_cv\",\n  \"cv_gt_010_pct\",\n  \"pt1_pass_pct\",\n  \"pt1_binom_p\",\n  \"pt2_pass_pct\",\n  \"pt2_binom_p\",\n  \"pt3_invariance_pct\",\n  \"pt3_invariance_pct_halved\",\n  \"pt4_flag_pct\",\n  \"pt1_pass_pct_strict_gt0_diagnostic\",\n  \"pt4_reactive_weight_up_pct\",\n  \"pt4_var95_up_pct\"\n ],\n \"T8_regimes_economic.csv\": [\n  \"method\",\n  \"overlay\",\n  \"cost\",\n  \"did_regime_pct\",\n  \"regime_ci_low\",\n  \"regime_ci_high\",\n  \"regime_p\",\n  \"n_high\",\n  \"n_low\",\n  \"sharpe\",\n  \"sharpe_diff_vs_b6\",\n  \"sharpe_diff_ci_low\",\n  \"sharpe_diff_ci_high\",\n  \"ann_return\",\n  \"ann_vol\",\n  \"max_drawdown\",\n  \"turnover\",\n  \"worst_5pct_day\",\n  \"gpu_seconds\",\n  \"gpu_seconds_stage_only\",\n  \"gain_pct_per_gpu_s\"\n ],\n \"T9_robustness.csv\": [\n  \"check\",\n  \"diff_pct\",\n  \"ci_low\",\n  \"ci_high\",\n  \"p_value\",\n  \"verdict_uncorrected\",\n  \"note\",\n  \"bh_fdr_q\",\n  \"fomc_model\",\n  \"fomc_system\",\n  \"fomc_n_cells\",\n  \"fomc_n_cell_days\",\n  \"fomc_loss_norm\",\n  \"fomc_e1_loss_norm\",\n  \"fomc_imputed_cells\",\n  \"fomc_e1_imputed_cells\",\n  \"fomc_median_l1\",\n  \"fomc_mean_l1\",\n  \"fomc_share_l1_lt_010_pct\",\n  \"noise_floor_n\",\n  \"noise_floor_median_l1\",\n  \"noise_floor_mean_l1\",\n  \"noise_floor_share_l1_lt_010_pct\",\n  \"fomc_median_l1_halved\",\n  \"fomc_mean_l1_halved\",\n  \"noise_floor_median_l1_halved\",\n  \"noise_floor_mean_l1_halved\"\n ],\n \"noise_floor_temp0_reorder.csv\": [\n  \"model\",\n  \"system\",\n  \"n\",\n  \"median_l1\",\n  \"mean_l1\",\n  \"share_l1_lt_010_pct\",\n  \"median_l1_halved\",\n  \"mean_l1_halved\",\n  \"share_l1_lt_010_pct_halved\"\n ]\n}\n")


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "scoring"
    (src / "tables").mkdir(parents=True)
    (src / "figures").mkdir()
    ids = {
        "T2": [{"model": "B1"}],
        "T3": [{"method": "Pooled_M1", "diff_vs_b6_pct": "-1.235"}, {"method": "B6"}, {"method": "ORACLE_STATIC"}],
        "T4": [{"family": "MCS", "comparison": "MCS_B6"}, {"family": "F1_Holm_m2", "comparison": "Pooled_M1_vs_B6"}],
        "T5": [{"model": "qwen3-8b", "system": "M1"}],
        "T6": [{"method": "Pooled_M1"}],
        "T7": [{"model": "qwen3-8b", "system": "M1"}],
        "T8": [{"method": "Pooled_M1", "overlay": "vol_target", "cost": "10bps"}],
        "T9": [{"check": "LOPO_drop_P1"}],
        "F3": [{"test": "secondary"}],
        "NF": [{"model": "qwen3-8b", "system": "M1"}],
        "T1": [{"component": c, "detail": "mock"} for c in ["Portfolios", "Windows", "Candidates (K=9)", "Comparators", "LLMs"]],
    }
    for t, name in gr.FILES.items():
        cols = SCHEMA[name]
        with (src / "tables" / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for item in ids[t]:
                row = {c: "0.5" for c in cols}
                row.update(item)
                w.writerow(row)
    for f in gr.FIGURES:
        (src / "figures" / f"{f}.pdf").write_bytes(b"%PDF-1.4\n%% mock fixture\n")
    (src / "analysis_summary.json").write_text(json.dumps({"mock_dev": True}))
    return src


def test_bibliography_uses_only_verified_csv():
    rows = build_references.read_rows(PAPER / "references_verified.csv")
    generated, _ = build_references.build(rows)
    assert generated == (PAPER / "references.bib").read_text()
    minimal = {"key": "example", "title": "A Title", "authors": "", "year": "", "venue": "",
               "doi_or_arxiv": "", "url_opened": "", "verified": "yes"}
    text, gaps = build_references.build([minimal])
    assert "author" not in text and "year" not in text and "doi" not in text
    assert gaps[0]["key"] == "example"
    with pytest.raises(ValueError, match="not marked verified"):
        build_references.build([{**minimal, "verified": "no"}])


def test_generated_values_trace_to_csv_and_detect_changes(source, tmp_path):
    with pytest.raises(ValueError, match="mock"):
        gr.generate(source)
    files, copies = gr.generate(source, allow_mock=True)
    out = tmp_path / "generated"
    gr.write_output(out, files, copies, True)
    trace = json.loads((out / "trace.json").read_text())
    key = "T3|Pooled_M1|diff_vs_b6_pct"
    assert trace["values"][key]["raw"] == "-1.235"
    assert trace["values"][key]["latex"] == r"\ensuremath{-1.24}"
    assert r"\Res{" + key + "}" in (out / "t2.tex").read_text()
    assert "\\PaperMocktrue" in (out / "results.tex").read_text()
    gr.verify(out)
    p = source / "tables" / gr.FILES["T3"]
    p.write_text(p.read_text().replace("-1.235", "-2.000"))
    with pytest.raises(ValueError):
        gr.verify(out)


def test_mock_and_unvalidated_output_are_rejected(source):
    files, copies = gr.generate(source, allow_mock=True)
    target = PAPER / "generated-test-should-not-exist"
    with pytest.raises(ValueError, match="outside the repository"):
        gr.write_output(target, files, copies, True)
    assert not target.exists()
    (source / "analysis_summary.json").write_text(json.dumps({"mock_dev": False}))
    with pytest.raises(ValueError, match="input validation"):
        gr.generate(source)


def test_missing_values_and_escaping():
    assert gr.fmt("diff_vs_b6_pct", "") == "--"
    assert gr.fmt("p_value", "0.0001") == r"\textless{}0.001"
    assert gr.tex("10% & x_y") == r"10\% \& x\_\allowbreak{}y"


def test_citation_checker_rejects_unknown_keys_and_pending_final(tmp_path, monkeypatch, source):
    assert check_citations.check((PAPER / "pending").resolve()) == []
    assert check_citations.check((PAPER / "pending").resolve(), final=True)
    files, copies = gr.generate(source, allow_mock=True)
    out = tmp_path / "generated"
    gr.write_output(out, files, copies, True)
    extra = tmp_path / "extra.tex"
    extra.write_text(r"\cite{does_not_exist} % ignored" + "\n" + r"\Res{T3|unknown|value}")
    original = check_citations.collect

    def collect(roots, generated):
        result = original(roots, generated)
        result[extra] = check_citations.strip_comments(extra.read_text())
        return result

    monkeypatch.setattr(check_citations, "collect", collect)
    errors = check_citations.check(out.resolve(), final=True)
    assert any("does_not_exist" in e for e in errors)
    assert any("T3|unknown|value" in e for e in errors)
    assert any("mock" in e.lower() for e in errors)


def test_comments_are_ignored():
    assert check_citations.strip_comments(r"5\% \cite{a} % \cite{b}") == r"5\% \cite{a} "
