"""INT8 PTQ ablation: stage planning, selection on val, analysis tables and an end-to-end run on tiny checkpoints."""
from dataclasses import replace

import matplotlib
import pandas as pd
import pytest

from eo_edge_zoo import quant_ablation as qa
from eo_edge_zoo.quantize import QUANT_COLS, QuantConfig

matplotlib.use("Agg")
BASELINE = QuantConfig("minmax", ops="all", calib_n=256, calib_seed=0)
CKPTS = {"aaaa": ("resnet50", 0), "bbbb": ("resnet50", 1), "cccc": ("vit_s16", 0), "dddd": ("vit_s16", 1)}


def make_spec(tmp_path, **kwargs) -> qa.QuantAblationSpec:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(exist_ok=True)
    for name in CKPTS:
        (ckpt_dir / f"{name}.pt").touch()
    fields = dict(ckpt_dir=str(ckpt_dir), out=str(tmp_path / "quant_ablation.csv"), onnx_dir=str(tmp_path / "onnx"),
                  baseline=BASELINE, calibs=["minmax", "p99.99", "entropy"], ops=["all", "compute"],
                  calib_n=[1024], exclude_k=[1, 3], calib_seeds=[1, 2])
    return qa.QuantAblationSpec(**(fields | kwargs))


def rows(configs_and_val: dict[QuantConfig, float], test_offset: float = -0.01) -> pd.DataFrame:
    """ok rows for every checkpoint; val INT8 top-1 per config as given, test = val + offset (+0.01 for seed 1)."""
    out = []
    for name, (backbone, seed) in CKPTS.items():
        for qcfg, val in configs_and_val.items():
            out.append(dict.fromkeys(QUANT_COLS) | qcfg.columns() | dict(
                config_hash=name, backbone=backbone, init="imagenet_rgb", seed=seed, status="ok",
                top1_val_int8=val, top1_test_int8=val + test_offset + 0.01 * seed, top1_test_fp32=0.99,
                top1_val_fp32=0.99, ort_int8_ms=10.0))
    return pd.DataFrame(out)


def factorial_rows(spec, best=None, best_val=0.9):
    """Every factorial cell at val 0.5, `best` (default none) at best_val."""
    return rows({qcfg: (best_val if qcfg == best else 0.5) for qcfg in spec.factorial_configs()})


def test_factorial_cells_start_with_the_baseline_and_cover_every_combination(tmp_path):
    spec = make_spec(tmp_path)
    cells = spec.factorial_configs()
    assert cells[0] == BASELINE and len(cells) == len(set(cells)) == 6
    assert {(c.calib, c.ops) for c in cells} == {(a, b) for a in spec.calibs for b in spec.ops}
    planner = qa.Planner(spec, pd.DataFrame(columns=QUANT_COLS))
    assert len(planner.jobs("factorial")) == 4 * 6


def test_later_stage_refuses_to_start_before_the_factorial_is_done(tmp_path):
    spec = make_spec(tmp_path)
    partial = factorial_rows(spec).iloc[:-1]
    with pytest.raises(RuntimeError, match="factorial"):
        qa.Planner(spec, partial).jobs("calib_n")


def test_best_config_is_chosen_per_backbone_on_val_and_ties_keep_the_earlier_candidate(tmp_path):
    spec = make_spec(tmp_path)
    best = QuantConfig.from_calib("p99.99", ops="compute", calib_n=256, calib_seed=0)
    frame = factorial_rows(spec, best)
    frame.loc[frame.backbone == "vit_s16", "top1_val_int8"] = 0.5  # all tied for ViT
    frame.loc[frame.backbone == "vit_s16", "top1_test_int8"] = 0.99  # test must not influence the choice
    planner = qa.Planner(spec, frame)
    jobs = planner.jobs("calib_n")
    chosen = {(qa._hash(path), qcfg.name) for path, qcfg in jobs}
    assert chosen == {("aaaa", "p99.99_compute_n1024_s0_k0"), ("bbbb", "p99.99_compute_n1024_s0_k0"),
                      ("cccc", "minmax_all_n1024_s0_k0"), ("dddd", "minmax_all_n1024_s0_k0")}


def test_exclude_then_leave_one_out_then_seed_stages_build_on_the_chosen_configs(tmp_path):
    spec = make_spec(tmp_path)
    best = QuantConfig.from_calib("entropy", ops="compute", calib_n=256, calib_seed=0)
    frame = factorial_rows(spec, best)
    more = QuantConfig.from_calib("entropy", ops="compute", calib_n=1024, calib_seed=0)
    frame = pd.concat([frame, rows({more: 0.95})])  # more images help: next stages start from n=1024
    exclude = qa.Planner(spec, frame).jobs("exclude")
    assert {qcfg.name for _, qcfg in exclude} == {"entropy_compute_n1024_s0_k1", "entropy_compute_n1024_s0_k3"}
    final = QuantConfig.from_calib("entropy", ops="compute", calib_n=1024, calib_seed=0, exclude_k=3)
    frame = pd.concat([frame, rows({QuantConfig.from_calib("entropy", ops="compute", calib_n=1024, calib_seed=0,
                                                           exclude_k=1): 0.9, final: 0.97})])
    planner = qa.Planner(spec, frame)
    assert planner.selection("resnet50") == qa.Selection(best, more, final)
    loo = set(dict.fromkeys(qcfg for _, qcfg in planner.jobs("leave_one_out")))
    assert {qcfg.name for qcfg in loo} == {"minmax_compute_n1024_s0_k3", "entropy_all_n1024_s0_k3",
                                           "entropy_compute_n256_s0_k3", "entropy_compute_n1024_s0_k0"}
    new = [qcfg for qcfg in loo if qcfg.name not in set(frame.quant_config)]  # n1024_k0 already ran: no new row
    assert len(new) == 3
    frame = pd.concat([frame, rows(dict.fromkeys(new, 0.8))])
    seeds = {qcfg.name for _, qcfg in qa.Planner(spec, frame).jobs("calib_seed")}
    assert seeds == {"minmax_all_n256_s1_k0", "minmax_all_n256_s2_k0", "entropy_compute_n1024_s1_k3",
                     "entropy_compute_n1024_s2_k3"}


def test_pair_best_table_compares_each_init_with_the_backbone_choice_and_ignores_other_draws(tmp_path):
    spec = make_spec(tmp_path, calib_n=[], exclude_k=[])
    pooled = QuantConfig.from_calib("p99.99", ops="compute", calib_n=256, calib_seed=0)
    entropy = QuantConfig("entropy", ops="all", calib_n=256, calib_seed=0)
    frame = factorial_rows(spec)
    frame["init"] = frame.config_hash.map({"aaaa": "imagenet_rgb", "bbbb": "s2_ssl"}).fillna("imagenet_rgb")
    vals = {("aaaa", pooled.name): 0.9, ("bbbb", pooled.name): 0.7, ("aaaa", entropy.name): 0.5,
            ("bbbb", entropy.name): 0.95}
    for (name, config), val in vals.items():
        frame.loc[(frame.config_hash == name) & (frame.quant_config == config), "top1_val_int8"] = val
    other_draw = rows({replace(entropy, calib_seed=1): 0.99}).query("config_hash == 'aaaa'").assign(init="imagenet_rgb")
    table = qa.pair_best_table(qa.Planner(spec, pd.concat([frame, other_draw])))
    rgb, ssl = table.loc[("resnet50", "imagenet_rgb")], table.loc[("resnet50", "s2_ssl")]
    assert rgb.backbone_choice == rgb.pair_best == pooled.name and rgb.val_gap_pp == 0
    assert ssl.backbone_choice == pooled.name and ssl.pair_best == entropy.name
    assert ssl.val_gap_pp == pytest.approx(25)


def test_ladder_adds_fixes_in_cost_order_and_reports_paired_deltas(tmp_path):
    final = QuantConfig.from_calib("p99.99", ops="compute", calib_n=256, calib_seed=0, exclude_k=1)
    steps = qa.ladder_configs(final, BASELINE)
    assert [qcfg.name for _, qcfg in steps] == [
        "minmax_all_n256_s0_k0", "p99.99_all_n256_s0_k0", "p99.99_compute_n256_s0_k0", "p99.99_compute_n256_s0_k0",
        "p99.99_compute_n256_s0_k1"]
    spec = make_spec(tmp_path, calib_n=[], exclude_k=[1])
    frame = pd.concat([rows({qcfg: 0.5 for qcfg in spec.factorial_configs()
                             if qcfg.name not in ("p99.99_all_n256_s0_k0", "p99.99_compute_n256_s0_k0")}),
                       rows({QuantConfig.from_calib("p99.99", calib_seed=0): 0.7,
                             QuantConfig.from_calib("p99.99", ops="compute", calib_seed=0): 0.9, final: 0.95})])
    planner = qa.Planner(spec, frame)
    table = qa.ladder(planner)
    resnet = table[table.backbone == "resnet50"].set_index("step")
    assert resnet.loc["+ calibration", "delta"] == pytest.approx(20) and resnet.loc["+ op selection", "delta"] == (
        pytest.approx(20))
    assert resnet.loc["+ calibration images", "delta"] == 0 and resnet.loc["+ layers kept in float", "delta"] == (
        pytest.approx(5))
    assert resnet.loc["baseline", "int8"] == pytest.approx(100 * (0.5 - 0.01 + 0.005))  # mean over seeds 0, 1
    assert not qa.ladder_table(planner).empty and not qa.selection_table(planner).empty


def test_seed_variance_separates_draws_from_checkpoints(tmp_path):
    spec = make_spec(tmp_path, calibs=["minmax"], ops=["all"], calib_n=[], exclude_k=[], calib_seeds=[1])
    draw1 = QuantConfig(calib_seed=1)
    frame = pd.concat([rows({BASELINE: 0.5}), rows({draw1: 0.7})])
    table = qa.seed_variance(qa.Planner(spec, frame)).loc[("resnet50", "imagenet_rgb", "baseline")]
    # per checkpoint, draws differ by 20 pp -> std 14.14; per draw, the two seeds differ by 1 pp -> std 0.71
    assert table.std_across_draws == pytest.approx(14.14, abs=0.01)
    assert table.std_across_checkpoints == pytest.approx(0.71, abs=0.01)
    assert (table.draws, table.checkpoints) == (2, 2)


@pytest.fixture
def tiny_checkpoints(tmp_path):
    """Two tiny FT runs (seeds 0 and 1) with saved weights."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from test_train import fake_eurosat

    from eo_edge_zoo.train import main as train_main
    data = fake_eurosat(n=32)
    for seed in (0, 1):
        train_main(["--set", "backbone=resnet50", "init=s2_ssl", "frac=1.0", "epochs=1", "bs=8", "img_size=32",
                    f"seed={seed}", "pretrained=false", "accelerator=cpu", "precision=32-true", "progress=false",
                    "save_ckpt=true", f"out_dir={tmp_path}"], data=data)
    return tmp_path, data


def test_every_stage_runs_end_to_end_and_the_analysis_reads_it(tiny_checkpoints, monkeypatch):
    out_dir, data = tiny_checkpoints
    spec = qa.QuantAblationSpec(
        ckpt_dir=str(out_dir / "ckpt"), out=str(out_dir / "quant_ablation.csv"), onnx_dir=str(out_dir / "onnx"),
        baseline=QuantConfig(calib_n=8), calibs=["minmax", "p99.9"], ops=["all", "compute"], calib_n=[16],
        exclude_k=[1], calib_seeds=[1], latency_iters=0)
    real_jobs = qa.q.quantize_jobs
    monkeypatch.setattr(qa.q, "quantize_jobs", lambda *a, **k: real_jobs(*a, data={"eurosat": data}, **k))
    for stage in qa.STAGES:
        planner = qa.Planner(spec)
        assert len(planner.run(stage, dry_run=True)) == len(planner.jobs(stage)) > 0 or stage == "leave_one_out"
        frame = planner.run(stage)
        assert (frame.status == "ok").all(), frame.status[frame.status != "ok"].tolist()
    planner = qa.Planner(spec)
    assert len(qa.final_rows(planner)) == 2
    assert qa.factorial_table(planner).shape == (2, 2)
    assert set(qa.main_effects(planner).columns) >= {"calib p99.9", "ops compute"}
    assert not qa.seed_variance(planner).empty
    assert len(qa.pair_best_table(planner)) == 1  # one pair (resnet50 s2_ssl) with 2 checkpoints
    for stage in ("calib_n", "exclude"):
        deltas = qa.stage_deltas(planner, stage)
        assert len(deltas) == 1 and deltas["Δ test pp"].iloc[0]
    profiles = qa.sqnr_profiles(planner)
    assert set(profiles.seed) == {0, 1} and profiles.sqnr_db.notna().all()
    for figure in (qa.plot_factorial(planner), qa.plot_ladder(planner), qa.plot_sqnr(profiles)):
        assert figure.axes
    assert len(qa.Planner(spec).run("calib_seed", dry_run=True)) == 0  # resumable: everything done
