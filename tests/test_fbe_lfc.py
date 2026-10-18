import os
from types import SimpleNamespace

import numpy as np
import pytest

import fBE_LFC
from PyBolt import axion_grid
from PyBolt.processes import LeptonAnnihilationToAxionMB, PrimakoffScatteringMB


def test_lepton_properties_accepts_both_spellings():
    assert fBE_LFC.lepton_properties("muon") == fBE_LFC.lepton_properties("mu")
    assert fBE_LFC.lepton_properties("tau") == fBE_LFC.lepton_properties("taon")
    assert fBE_LFC.lepton_properties("electron") == fBE_LFC.lepton_properties("e")


def test_lepton_properties_is_case_insensitive():
    assert fBE_LFC.lepton_properties("MUON") == fBE_LFC.lepton_properties("muon")


def test_lepton_properties_masses_are_unchanged():
    assert fBE_LFC.lepton_properties("muon")[0] == pytest.approx(0.10565)
    assert fBE_LFC.lepton_properties("tau")[0] == pytest.approx(1.77686)
    assert fBE_LFC.lepton_properties("electron")[0] == pytest.approx(0.000511)


def test_lepton_properties_rejects_an_unknown_lepton():
    with pytest.raises(ValueError):
        fBE_LFC.lepton_properties("proton")


def test_tqdm_fallback_is_an_identity_when_the_module_is_absent():
    """The cluster env has no tqdm; the script must still run."""
    assert list(fBE_LFC.tqdm([1, 2, 3])) == [1, 2, 3]


def test_build_config_grid_matches_the_historical_hardcoded_values():
    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat"]
    )
    config = fBE_LFC.build_config(args)
    assert config.T_start == pytest.approx(1000 * 0.10565)
    assert len(config.x_lin) == 500
    assert config.x_lin[0] == pytest.approx(0.10565 / config.T_start)
    assert config.x_lin[-1] == pytest.approx(30.0)
    assert len(config.q_lin) == 250
    assert config.q_lin[0] == pytest.approx(0.01)
    assert config.q_lin[-1] == pytest.approx(20.0)
    assert config.simplify is False


def test_simplify_defaults_to_false():
    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat"]
    )
    assert args.simplify is False


def test_simplify_can_be_switched_on_and_back_off():
    base = ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat"]
    assert fBE_LFC.parse_args(base + ["--simplify"]).simplify is True
    assert fBE_LFC.parse_args(base + ["--no-simplify"]).simplify is False


@pytest.fixture
def config():
    args = fBE_LFC.parse_args(["--lepton", "muon", "--ratio", "1000", "--f_num", "5"])
    return fBE_LFC.build_config(args)


def fake_solver(f_a, config):
    return np.full(len(config.q_lin), 1.5e-3)


def exploding_solver(f_a, config):
    raise RuntimeError("integration failed")


def test_process_index_writes_a_single_row_part(tmp_path, config):
    outcome = fBE_LFC.process_index(
        3, 1.0e8, str(tmp_path), config, solver=fake_solver
    )
    assert outcome == "solved"
    path = tmp_path / axion_grid.part_filename(3)
    line = axion_grid.read_row(str(path))
    assert axion_grid.row_width(line) == 1 + len(config.q_lin)
    assert axion_grid.row_f_a(line) == pytest.approx(1.0e8)


def test_process_index_skips_an_existing_valid_part(tmp_path, config):
    fBE_LFC.process_index(3, 1.0e8, str(tmp_path), config, solver=fake_solver)
    outcome = fBE_LFC.process_index(
        3, 1.0e8, str(tmp_path), config, solver=exploding_solver
    )
    assert outcome == "skipped"


def test_process_index_overwrite_recomputes(tmp_path, config):
    fBE_LFC.process_index(3, 1.0e8, str(tmp_path), config, solver=fake_solver)
    outcome = fBE_LFC.process_index(
        3, 1.0e8, str(tmp_path), config, overwrite=True, solver=fake_solver
    )
    assert outcome == "solved"


def test_process_index_recomputes_a_part_of_the_wrong_width(tmp_path, config):
    """A part left over from a run with a different N_q must not be trusted."""
    path = tmp_path / axion_grid.part_filename(3)
    axion_grid.atomic_write_text(str(path), axion_grid.format_row(1.0e8, [1.0, 2.0]))
    outcome = fBE_LFC.process_index(
        3, 1.0e8, str(tmp_path), config, solver=fake_solver
    )
    assert outcome == "solved"
    assert axion_grid.row_width(axion_grid.read_row(str(path))) == 1 + len(config.q_lin)


def test_process_index_writes_a_fail_marker_and_no_part(tmp_path, config):
    outcome = fBE_LFC.process_index(
        3, 1.0e8, str(tmp_path), config, solver=exploding_solver
    )
    assert outcome == "failed"
    assert not (tmp_path / axion_grid.part_filename(3)).exists()
    marker = (tmp_path / axion_grid.fail_filename(3)).read_text()
    assert "integration failed" in marker
    assert "1.00000e+08" in marker


def test_a_successful_retry_clears_the_stale_fail_marker(tmp_path, config):
    fBE_LFC.process_index(3, 1.0e8, str(tmp_path), config, solver=exploding_solver)
    fBE_LFC.process_index(3, 1.0e8, str(tmp_path), config, solver=fake_solver)
    assert not (tmp_path / axion_grid.fail_filename(3)).exists()


def test_dry_run_writes_a_row_of_the_right_width_without_solving(tmp_path, config):
    outcome = fBE_LFC.process_index(
        3, 1.0e8, str(tmp_path), config, dry_run=True, solver=exploding_solver
    )
    assert outcome == "solved"
    line = axion_grid.read_row(str(tmp_path / axion_grid.part_filename(3)))
    assert axion_grid.row_width(line) == 1 + len(config.q_lin)


def test_select_indices_clips_the_last_chunk():
    f_vals = axion_grid.f_grid(1e7, 1e9, 5)
    assert list(fBE_LFC.select_indices(f_vals, 4, 4)) == [4]


def test_select_indices_returns_the_whole_grid_when_count_is_none():
    f_vals = axion_grid.f_grid(1e7, 1e9, 5)
    assert list(fBE_LFC.select_indices(f_vals, 0, None)) == [0, 1, 2, 3, 4]


def test_select_indices_past_the_end_is_empty():
    f_vals = axion_grid.f_grid(1e7, 1e9, 5)
    assert list(fBE_LFC.select_indices(f_vals, 9, 4)) == []


def test_build_meta_records_the_q_grid_and_simplify_flag():
    args = fBE_LFC.parse_args(["--lepton", "muon", "--ratio", "1000", "--f_num", "5"])
    meta = fBE_LFC.build_meta(args, fBE_LFC.build_config(args))
    assert meta["N_q"] == 250
    assert meta["q_start"] == pytest.approx(0.01)
    assert meta["q_end"] == pytest.approx(20.0)
    assert meta["q_spacing"] == "linear"
    assert meta["f_num"] == 5
    assert meta["simplify"] is False
    assert meta["lepton"] == "muon"


def test_main_rejects_both_output_and_parts_dir(tmp_path):
    exit_code = fBE_LFC.main([
        "--lepton", "muon", "--ratio", "1000",
        "--output", str(tmp_path / "out.dat"), "--parts-dir", str(tmp_path),
    ])
    assert exit_code == 2


def test_main_rejects_neither_output_nor_parts_dir():
    assert fBE_LFC.main(["--lepton", "muon", "--ratio", "1000"]) == 2


def test_pool_context_never_uses_fork():
    """fork can deadlock a child when the parent (numpy/scipy) has threads."""
    assert fBE_LFC.pool_context().get_start_method() in ("forkserver", "spawn")


def test_pool_worker_is_module_level_and_picklable():
    """multiprocessing.Pool can only dispatch a module-level function."""
    import pickle

    assert pickle.loads(pickle.dumps(fBE_LFC._pool_worker)) is fBE_LFC._pool_worker


def test_run_parts_with_nproc_solves_every_index(tmp_path):
    args = fBE_LFC.parse_args([
        "--lepton", "muon", "--ratio", "1000",
        "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
        "--parts-dir", str(tmp_path), "--dry-run", "--nproc", "2",
    ])
    config = fBE_LFC.build_config(args)
    f_vals = axion_grid.f_grid(args.f_min, args.f_max, args.f_num)

    counts = fBE_LFC.run_parts(args, config, f_vals)

    assert counts["solved"] == 6
    for index in range(6):
        assert (tmp_path / axion_grid.part_filename(index)).is_file()


def nbe_config():
    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--f_num", "5", "--mode", "nbe"]
    )
    return fBE_LFC.build_config(args)


def test_q_grid_defaults():
    args = fBE_LFC.parse_args(["--lepton", "muon", "--ratio", "1000"])
    assert args.q_min == pytest.approx(1e-2)
    assert args.q_max == pytest.approx(20.0)
    assert args.q_num == 250

    q_lin = fBE_LFC.build_config(args).q_lin
    assert len(q_lin) == 250
    assert q_lin[0] == pytest.approx(1e-2)
    assert q_lin[-1] == pytest.approx(20.0)


def test_f_num_defaults_to_100():
    assert fBE_LFC.parse_args(["--lepton", "muon", "--ratio", "1000"]).f_num == 100


def test_q_grid_is_overridable_and_stays_uniform():
    """The derivative stencil assumes uniform spacing, so the grid must be linear."""
    args = fBE_LFC.parse_args([
        "--lepton", "muon", "--ratio", "1000",
        "--q_min", "0.05", "--q_max", "15", "--q_num", "7",
    ])
    q_lin = fBE_LFC.build_config(args).q_lin
    assert len(q_lin) == 7
    spacings = np.diff(q_lin)
    assert np.allclose(spacings, spacings[0])


def test_q_grid_settings_reach_the_metadata_and_row_width():
    args = fBE_LFC.parse_args([
        "--lepton", "muon", "--ratio", "1000",
        "--q_min", "0.05", "--q_max", "15", "--q_num", "7",
    ])
    config = fBE_LFC.build_config(args)
    meta = fBE_LFC.build_meta(args, config)
    assert meta["N_q"] == 7
    assert meta["q_start"] == pytest.approx(0.05)
    assert meta["q_end"] == pytest.approx(15.0)
    assert meta["n_columns"] == 8
    assert fBE_LFC.expected_columns(config) == 8


def test_fbe_run_records_the_q_grid_in_the_parts_dir(tmp_path):
    run_parts_once([
        "--lepton", "muon", "--ratio", "1000",
        "--f_min", "1e7", "--f_max", "1e9", "--f_num", "3",
        "--q_num", "7", "--parts-dir", str(tmp_path), "--dry-run",
    ])
    text = axion_grid.read_q_grid_text(str(tmp_path))
    assert text is not None
    assert len(text.strip().split(",")) == 7


def test_serial_fbe_output_carries_the_q_header(tmp_path, monkeypatch):
    output = tmp_path / "serial.dat"
    args = fBE_LFC.parse_args([
        "--lepton", "muon", "--ratio", "1000",
        "--f_min", "1e7", "--f_max", "1e9", "--f_num", "2",
        "--q_num", "4", "--output", str(output),
    ])
    config = fBE_LFC.build_config(args)

    monkeypatch.setattr(fBE_LFC, "solve_distribution",
                        lambda f_a, cfg: np.zeros(len(cfg.q_lin)))
    fBE_LFC.run_serial(config, axion_grid.f_grid(1e7, 1e9, 2), str(output))

    lines = output.read_text().splitlines()
    assert lines[0] == "# f_a, f(q)"
    assert lines[1].startswith("# q,")
    assert len(lines[1].split(",")) == len(lines[2].split(","))
    assert axion_grid.read_q_grid_from_file(str(output)) is not None


def test_nbe_run_records_no_q_grid(tmp_path):
    run_parts_once([
        "--lepton", "muon", "--ratio", "1000",
        "--f_min", "1e7", "--f_max", "1e9", "--f_num", "3",
        "--mode", "nbe", "--parts-dir", str(tmp_path), "--dry-run",
    ])
    assert axion_grid.read_q_grid_text(str(tmp_path)) is None


def test_mode_defaults_to_fbe():
    args = fBE_LFC.parse_args(["--lepton", "muon", "--ratio", "1000"])
    assert args.mode == "fbe"
    assert fBE_LFC.build_config(args).mode == "fbe"


def test_expected_columns_differs_by_mode(config):
    assert fBE_LFC.expected_columns(config) == 1 + len(config.q_lin)
    assert fBE_LFC.expected_columns(nbe_config()) == 2


def test_header_differs_by_mode(config):
    assert fBE_LFC.header_for(config) == "# f_a, f(q)\n"
    assert fBE_LFC.header_for(nbe_config()) == "# f_a, Y\n"


def test_nbe_part_has_two_columns(tmp_path):
    def fake_nbe_solver(f_a, config):
        return np.array([3.25e-9])

    outcome = fBE_LFC.process_index(
        2, 1.0e8, str(tmp_path), nbe_config(), solver=fake_nbe_solver
    )
    assert outcome == "solved"
    line = axion_grid.read_row(str(tmp_path / axion_grid.part_filename(2)))
    assert line == "1.00000e+08,3.25000e-09"


def test_nbe_dry_run_has_two_columns(tmp_path):
    fBE_LFC.process_index(2, 1.0e8, str(tmp_path), nbe_config(), dry_run=True)
    line = axion_grid.read_row(str(tmp_path / axion_grid.part_filename(2)))
    assert axion_grid.row_width(line) == 2


def test_an_fbe_part_is_not_accepted_by_an_nbe_run(tmp_path, config):
    """Wrong-mode leftovers must be recomputed, not silently reused."""
    fBE_LFC.process_index(2, 1.0e8, str(tmp_path), config, dry_run=True)

    def fake_nbe_solver(f_a, config):
        return np.array([3.25e-9])

    outcome = fBE_LFC.process_index(
        2, 1.0e8, str(tmp_path), nbe_config(), solver=fake_nbe_solver
    )
    assert outcome == "solved"
    line = axion_grid.read_row(str(tmp_path / axion_grid.part_filename(2)))
    assert axion_grid.row_width(line) == 2


def test_build_meta_records_mode_columns_and_header():
    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--f_num", "5", "--mode", "nbe"]
    )
    meta = fBE_LFC.build_meta(args, fBE_LFC.build_config(args))
    assert meta["mode"] == "nbe"
    assert meta["n_columns"] == 2
    assert meta["header"] == "# f_a, Y\n"


def test_solve_for_mode_dispatches_on_mode(monkeypatch, config):
    calls = []
    monkeypatch.setattr(fBE_LFC, "solve_distribution",
                        lambda f_a, cfg: calls.append("fbe") or np.zeros(1))
    monkeypatch.setattr(fBE_LFC, "solve_number_density",
                        lambda f_a, cfg: calls.append("nbe") or np.zeros(1))

    fBE_LFC.solve_for_mode(1.0e8, config)
    fBE_LFC.solve_for_mode(1.0e8, nbe_config())
    assert calls == ["fbe", "nbe"]


def run_parts_once(argv):
    args = fBE_LFC.parse_args(argv)
    config = fBE_LFC.build_config(args)
    f_vals = axion_grid.f_grid(args.f_min, args.f_max, args.f_num)
    return fBE_LFC.run_parts(args, config, f_vals)


def channel_config(channel):
    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat",
         "--channel", channel])
    return fBE_LFC.build_config(args)


def test_channel_defaults_to_combined():
    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat"])
    assert args.channel == "combined"
    assert fBE_LFC.build_config(args).channel == "combined"


def test_combined_builds_both_processes():
    processes = fBE_LFC.make_processes(channel_config("combined"), 1e-7)
    assert len(processes) == 2
    assert isinstance(processes[0], LeptonAnnihilationToAxionMB)
    assert isinstance(processes[1], PrimakoffScatteringMB)


def test_annihilation_builds_only_the_annihilation_process():
    processes = fBE_LFC.make_processes(channel_config("annihilation"), 1e-7)
    assert len(processes) == 1
    assert isinstance(processes[0], LeptonAnnihilationToAxionMB)


def test_primakoff_builds_only_the_primakoff_process():
    processes = fBE_LFC.make_processes(channel_config("primakoff"), 1e-7)
    assert len(processes) == 1
    assert isinstance(processes[0], PrimakoffScatteringMB)


def test_an_unknown_channel_is_rejected():
    with pytest.raises(SystemExit):
        fBE_LFC.parse_args(
            ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat",
             "--channel", "bremsstrahlung"])


def test_a_single_process_channel_tabulates_only_its_own_kernel():
    """Half the donors means half the tabulation cost."""
    config = channel_config("primakoff")
    config.x_lin = np.linspace(config.x_lin[0], config.x_lin[-1], 3)
    config.q_lin = np.linspace(config.q_lin[0], config.q_lin[-1], 3)

    donors = fBE_LFC.build_kernel_tables(config)

    assert len(donors) == 1
    assert isinstance(donors[0], PrimakoffScatteringMB)


def test_channel_reaches_the_metadata_only_when_it_is_not_the_default():
    """An unconditional key would make every pre-existing parts dir mismatch."""
    combined = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat"])
    assert "channel" not in fBE_LFC.build_meta(
        combined, fBE_LFC.build_config(combined))

    primakoff = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat",
         "--channel", "primakoff"])
    assert fBE_LFC.build_meta(
        primakoff, fBE_LFC.build_config(primakoff))["channel"] == "primakoff"


def test_t_start_ratio_is_the_flag_and_ratio_still_works():
    """--ratio predates the reheating backgrounds; it stays as an alias."""
    named = fBE_LFC.parse_args(
        ["--lepton", "muon", "--t-start-ratio", "1000", "--output", "out.dat"])
    aliased = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat"])

    assert named.ratio == aliased.ratio == 1000.0


def test_metadata_records_the_starting_temperature_under_its_own_name():
    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat"])
    config = fBE_LFC.build_config(args)
    meta = fBE_LFC.build_meta(args, config)

    assert meta["T_start"] == pytest.approx(1000 * meta["m_lepton"])
    assert "T_reh" not in meta


def test_a_parts_dir_using_the_legacy_T_reh_key_still_resumes(tmp_path):
    """Directories written before the rename must not read as a mismatch."""
    args = fBE_LFC.parse_args([
        "--lepton", "muon", "--ratio", "1000",
        "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
        "--parts-dir", str(tmp_path), "--dry-run",
    ])
    config = fBE_LFC.build_config(args)
    meta = fBE_LFC.build_meta(args, config)

    legacy = dict(meta)
    legacy["T_reh"] = legacy.pop("T_start")
    axion_grid.write_meta_if_absent(str(tmp_path), legacy)

    fBE_LFC.check_meta_matches(str(tmp_path), meta)  # must not raise


def test_a_legacy_parts_dir_with_a_different_start_still_mismatches(tmp_path):
    """Translating the key must not blunt the check it feeds."""
    args = fBE_LFC.parse_args([
        "--lepton", "muon", "--ratio", "1000",
        "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
        "--parts-dir", str(tmp_path), "--dry-run",
    ])
    meta = fBE_LFC.build_meta(args, fBE_LFC.build_config(args))

    legacy = dict(meta)
    legacy["T_reh"] = 1.0  # a different starting temperature
    del legacy["T_start"]
    axion_grid.write_meta_if_absent(str(tmp_path), legacy)

    with pytest.raises(fBE_LFC.ParameterMismatch) as caught:
        fBE_LFC.check_meta_matches(str(tmp_path), meta)
    assert "T_start" in str(caught.value)


def test_rerunning_identical_parameters_is_allowed(tmp_path):
    argv = ["--lepton", "muon", "--ratio", "1000",
            "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
            "--parts-dir", str(tmp_path), "--dry-run"]
    run_parts_once(argv)
    counts = run_parts_once(argv)
    assert counts["skipped"] == 6


def test_rerunning_with_a_different_f_range_is_refused(tmp_path):
    run_parts_once(["--lepton", "muon", "--ratio", "1000",
                    "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
                    "--parts-dir", str(tmp_path), "--dry-run"])

    with pytest.raises(fBE_LFC.ParameterMismatch) as caught:
        run_parts_once(["--lepton", "muon", "--ratio", "1000",
                        "--f_min", "1e6", "--f_max", "1e9", "--f_num", "6",
                        "--parts-dir", str(tmp_path), "--dry-run"])
    assert "f_min" in str(caught.value)


def test_rerunning_with_a_different_mode_is_refused(tmp_path):
    run_parts_once(["--lepton", "muon", "--ratio", "1000",
                    "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
                    "--parts-dir", str(tmp_path), "--dry-run"])

    with pytest.raises(fBE_LFC.ParameterMismatch) as caught:
        run_parts_once(["--lepton", "muon", "--ratio", "1000",
                        "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
                        "--mode", "nbe",
                        "--parts-dir", str(tmp_path), "--dry-run"])
    assert "mode" in str(caught.value)


def test_rerunning_with_a_different_simplify_is_refused(tmp_path):
    run_parts_once(["--lepton", "muon", "--ratio", "1000",
                    "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
                    "--parts-dir", str(tmp_path), "--dry-run"])

    with pytest.raises(fBE_LFC.ParameterMismatch) as caught:
        run_parts_once(["--lepton", "muon", "--ratio", "1000",
                        "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
                        "--simplify",
                        "--parts-dir", str(tmp_path), "--dry-run"])
    assert "simplify" in str(caught.value)


def test_mismatch_makes_main_exit_two(tmp_path):
    run_parts_once(["--lepton", "muon", "--ratio", "1000",
                    "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
                    "--parts-dir", str(tmp_path), "--dry-run"])

    exit_code = fBE_LFC.main(["--lepton", "muon", "--ratio", "500",
                              "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
                              "--parts-dir", str(tmp_path), "--dry-run"])
    assert exit_code == 2


def test_run_parts_with_nproc_is_resumable(tmp_path):
    args = fBE_LFC.parse_args([
        "--lepton", "muon", "--ratio", "1000",
        "--f_min", "1e7", "--f_max", "1e9", "--f_num", "6",
        "--parts-dir", str(tmp_path), "--dry-run", "--nproc", "2",
    ])
    config = fBE_LFC.build_config(args)
    f_vals = axion_grid.f_grid(args.f_min, args.f_max, args.f_num)

    fBE_LFC.run_parts(args, config, f_vals)
    counts = fBE_LFC.run_parts(args, config, f_vals)

    assert counts["skipped"] == 6
    assert counts["solved"] == 0


@pytest.mark.parametrize("ratio", ["0.01", "0.0", "-5"])
def test_a_start_too_cold_to_reach_x_fin_is_rejected(ratio):
    """1/ratio >= X_FIN would make x_lin decrease and the solver run backwards."""
    args = fBE_LFC.parse_args(["--lepton", "muon", "--ratio", ratio,
                               "--output", "out.dat"])
    with pytest.raises(ValueError, match="t-start-ratio"):
        fBE_LFC.build_config(args)


def test_serial_main_exits_nonzero_when_a_point_fails(tmp_path, monkeypatch):
    def failing(f_a, config):
        raise RuntimeError("integration failed")

    monkeypatch.setattr(fBE_LFC, "solve_for_mode", failing)

    code = fBE_LFC.main(["--lepton", "muon", "--ratio", "1000", "--f_num", "2",
                         "--q_num", "4", "--output", str(tmp_path / "out.dat")])

    assert code != 0


def test_serial_main_exits_zero_when_every_point_solves(tmp_path, monkeypatch):
    monkeypatch.setattr(fBE_LFC, "solve_for_mode",
                        lambda f_a, cfg: np.zeros(len(cfg.q_lin)))

    code = fBE_LFC.main(["--lepton", "muon", "--ratio", "1000", "--f_num", "2",
                         "--q_num", "4", "--output", str(tmp_path / "out.dat")])

    assert code == 0


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("mode", ["fbe", "nbe"])
def test_the_scan_uses_no_deprecated_api(mode, monkeypatch):
    """Registration is what this checks; the solves are stubbed, since an
    untabulated muon fBE takes minutes."""

    from PyBolt import boltzmann_solver as bz

    def fake_fbe(self, f0=None, solver_options=None, *, f_init=None):
        if f0 is not None:
            pytest.fail("f0 passed")
        return SimpleNamespace(q2f=np.zeros((len(self.getX()), len(self.getQ()))))

    def fake_nbe(self, x, Rate=None, Y0=0.0, solver_options=None):
        if Rate is not None:
            pytest.fail("Rate passed")
        return SimpleNamespace(Y=np.zeros(len(x)))

    monkeypatch.setattr(bz.Model, "solve_fBE", fake_fbe)
    monkeypatch.setattr(bz.Model, "solve_nBE", fake_nbe)
    args = fBE_LFC.parse_args(["--lepton", "muon", "--ratio", "1000", "--mode", mode,
                               "--q_num", "30", "--output", "out.dat"])

    fBE_LFC.solve_for_mode(1e8, fBE_LFC.build_config(args))
