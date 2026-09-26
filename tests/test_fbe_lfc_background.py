"""Selecting an expansion history from the command line.

``--ratio`` and the output paths are deliberately untouched, so existing shell
scripts and existing parts directories keep working. A standard-background run must
also produce byte-identical meta.json, or check_meta_matches would refuse to resume
any parts directory built before this feature existed.
"""

import pytest

import fBE_LFC
from PyBolt.background import (
    PerturbativeReheating,
    StandardCosmology,
    SuddenDecayReheating,
)

M_MUON = 0.10565


def config_for(*extra):
    argv = ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat"] + list(extra)
    return fBE_LFC.build_config(fBE_LFC.parse_args(argv))


# -- the starting temperature -------------------------------------------------


def test_config_exposes_the_start_temperature_under_its_real_name():
    """T_start is where the run begins, and sets the first x node."""

    config = config_for()

    assert config.T_start == pytest.approx(1000 * M_MUON)
    assert config.x_lin[0] == pytest.approx(M_MUON / config.T_start)


# -- default stays standard ---------------------------------------------------


def test_default_background_is_the_standard_cosmology():
    assert isinstance(config_for().background, StandardCosmology)


def test_standard_run_meta_is_unchanged_so_old_parts_dirs_still_resume():
    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat"]
    )
    meta = fBE_LFC.build_meta(args, fBE_LFC.build_config(args))

    assert "background" not in meta
    assert "background_T_rh_ratio" not in meta


# -- selecting a reheating background -----------------------------------------


def test_sudden_background_is_built_with_the_requested_T_rh():
    """The flag is in lepton masses; the background classes take GeV."""

    config = config_for("--bg", "sudden", "--t-rh-ratio", "10.0")

    assert isinstance(config.background, SuddenDecayReheating)
    assert config.background.T_rh == pytest.approx(10.0 * M_MUON)


def test_reheating_background_is_built_with_the_requested_T_rh():
    config = config_for("--bg", "reheating", "--t-rh-ratio", "10.0")

    assert isinstance(config.background, PerturbativeReheating)


def test_both_tiers_share_the_same_gamma_for_the_same_T_rh():
    """Otherwise comparing the cheap and the numerical background is meaningless."""

    sudden = config_for("--bg", "sudden", "--t-rh-ratio", "10.0").background
    reheating = config_for("--bg", "reheating", "--t-rh-ratio", "10.0").background

    assert reheating.Gamma == pytest.approx(sudden.Gamma)


def test_reheating_meta_records_the_background():
    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat",
         "--bg", "sudden", "--t-rh-ratio", "10.0"]
    )
    meta = fBE_LFC.build_meta(args, fBE_LFC.build_config(args))

    assert meta["background"] == "sudden"
    assert meta["background_T_rh_ratio"] == pytest.approx(10.0)
    assert meta["background_T_rh_GeV"] == pytest.approx(10.0 * M_MUON)


def test_the_old_GeV_meta_key_is_gone_so_stale_parts_dirs_cannot_be_misread():
    """It held GeV. Keeping the name would let 0.1 GeV be reread as 0.1 masses."""

    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat",
         "--bg", "sudden", "--t-rh-ratio", "10.0"]
    )
    meta = fBE_LFC.build_meta(args, fBE_LFC.build_config(args))

    assert "background_T_rh" not in meta


# -- errors -------------------------------------------------------------------


def test_T_max_is_passed_through_to_the_background():
    config = config_for("--bg", "reheating", "--t-rh-ratio", "1.0",
                        "--t-max-ratio", "3000")

    assert config.background.T_max == pytest.approx(3000 * M_MUON)


def test_starting_above_T_max_is_rejected():
    """--ratio 1000 starts the run at 1000 masses; a T_max of 300 cannot hold it."""

    with pytest.raises(ValueError, match="t-max"):
        config_for("--bg", "reheating", "--t-rh-ratio", "1.0",
                   "--t-max-ratio", "300")


def test_T_max_is_checked_for_the_sudden_background_too():
    """The bound is a statement about the scenario, not about which tier models it."""

    with pytest.raises(ValueError, match="t-max"):
        config_for("--bg", "sudden", "--t-rh-ratio", "1.0", "--t-max-ratio", "300")


def test_T_max_is_recorded_in_meta():
    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat",
         "--bg", "reheating", "--t-rh-ratio", "1.0", "--t-max-ratio", "3000"]
    )
    meta = fBE_LFC.build_meta(args, fBE_LFC.build_config(args))

    assert meta["background_T_max_ratio"] == pytest.approx(3000)
    assert meta["background_T_max_GeV"] == pytest.approx(3000 * M_MUON)


def test_omitting_T_max_leaves_it_out_of_meta():
    """So parts directories from before this flag existed still resume."""

    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat",
         "--bg", "sudden", "--t-rh-ratio", "10.0"]
    )
    meta = fBE_LFC.build_meta(args, fBE_LFC.build_config(args))

    assert "background_T_max_ratio" not in meta


def test_a_reheating_background_requires_T_rh():
    with pytest.raises(ValueError, match="--t-rh-ratio"):
        config_for("--bg", "sudden")


def test_T_rh_above_the_start_temperature_is_rejected():
    """The run would begin after reheating had already finished."""

    with pytest.raises(ValueError):
        config_for("--bg", "sudden", "--t-rh-ratio", "1e9")


def test_the_GeV_flags_are_a_hard_error_rather_than_a_silent_rescale():
    """Aliasing them would make every old command mean a different temperature."""

    with pytest.raises(SystemExit):
        config_for("--bg", "sudden", "--t-rh", "10.0")
    with pytest.raises(SystemExit):
        config_for("--bg", "sudden", "--t-rh-ratio", "10.0", "--t-max", "300.0")
