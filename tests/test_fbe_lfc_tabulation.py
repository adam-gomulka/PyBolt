"""Wiring the tabulated collision kernel into the generation script.

The kernel has no coupling under its integral, so one pair of tables serves an
entire f_a scan -- which is where the speedup is. Building them costs one full
adaptive evaluation per x node, so building them per f_a would throw the win away.
These tests are mostly about that: the tables are built once and shared.

``tabulate`` is recorded in ``meta.json`` only when it is on, following the same
convention as the background keys and for the same reason -- ``check_meta_matches``
compares every key, so writing it unconditionally would make every parts directory
created before this feature look like a parameter mismatch and refuse to resume.
"""

import numpy as np
import pytest

import fBE_LFC
from PyBolt.background import StandardCosmology


def small_config(tabulate=False, mode="fbe"):
    """A config small enough to solve twice inside a test."""

    m_lepton, g_lepton = fBE_LFC.lepton_properties("muon")

    return fBE_LFC.RunConfig(
        m_lepton=m_lepton,
        g_lepton=g_lepton,
        mDM=fBE_LFC.M_DM,
        g_x=fBE_LFC.G_X,
        T_start=1000 * m_lepton,
        x_lin=np.linspace(0.5, 5.0, 40),
        q_lin=np.linspace(1e-2, 20.0, 20),
        simplify=False,
        background=StandardCosmology(),
        mode=mode,
        tabulate=tabulate,
    )


# -- the flag and its metadata ------------------------------------------------


def test_tabulation_is_off_by_default_and_absent_from_meta():
    """Existing parts directories have no 'tabulate' key, so a default run must
    not write one or check_meta_matches would refuse to resume them."""

    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat"]
    )
    config = fBE_LFC.build_config(args)

    assert config.tabulate is False
    assert "tabulate" not in fBE_LFC.build_meta(args, config)


def test_tabulation_is_recorded_in_meta_when_enabled():
    """It changes the numbers at the 1e-5 level, so a tabulated run must never be
    merged into a directory of adaptive parts."""

    args = fBE_LFC.parse_args(
        ["--lepton", "muon", "--ratio", "1000", "--output", "out.dat", "--tabulate"]
    )
    config = fBE_LFC.build_config(args)

    assert config.tabulate is True
    assert fBE_LFC.build_meta(args, config)["tabulate"] is True


def test_tabulation_is_rejected_for_the_number_density_mode():
    """solve_nBE goes through rate(), which never touches the kernel. Accepting the
    flag there would spend minutes building a table nothing reads."""

    with pytest.raises(SystemExit):
        fBE_LFC.parse_args([
            "--lepton", "muon", "--ratio", "1000", "--output", "out.dat",
            "--mode", "nbe", "--tabulate",
        ])


# -- building the tables once -------------------------------------------------


def test_every_f_a_shares_one_table():
    """The point of the exercise: build once, reuse across the whole scan."""

    config = small_config(tabulate=True)
    config.kernel_tables = fBE_LFC.build_kernel_tables(config)

    first = fBE_LFC.make_processes(config, 1.0 / 1e8)
    second = fBE_LFC.make_processes(config, 1.0 / 5e8)

    for a, b in zip(first, second):
        assert a._kernel_table is b._kernel_table


def test_no_tables_are_built_when_tabulation_is_off():
    config = small_config(tabulate=False)

    for process in fBE_LFC.make_processes(config, 1.0 / 1e8):
        assert process._kernel_table is None


# -- both run modes honour the flag -------------------------------------------


def _record_solves(monkeypatch, config, run):
    """Run ``run`` with table building stubbed out; return (builds, tables seen)."""

    builds, seen = [], []
    sentinel = object()

    def fake_build(cfg):
        builds.append(cfg)
        return sentinel

    def fake_solver(f_a, cfg):
        seen.append(cfg.kernel_tables)
        return np.zeros(len(cfg.q_lin))

    monkeypatch.setattr(fBE_LFC, "build_kernel_tables", fake_build)
    run(fake_solver)
    return builds, seen, sentinel


def test_serial_mode_builds_the_tables_once_when_tabulating(monkeypatch, tmp_path):
    """--tabulate with --output used to be accepted and silently ignored: run_serial
    never built the tables, so every solve integrated the kernel adaptively and the
    run was an order of magnitude slower than the flag promised."""

    config = small_config(tabulate=True)
    builds, seen, sentinel = _record_solves(
        monkeypatch, config,
        lambda solver: fBE_LFC.run_serial(config, [1e7, 1e8, 1e9],
                                          str(tmp_path / "out.dat"), solver=solver))

    assert len(builds) == 1
    assert seen == [sentinel] * 3


def test_serial_mode_builds_no_tables_when_not_tabulating(monkeypatch, tmp_path):
    config = small_config(tabulate=False)
    builds, seen, _ = _record_solves(
        monkeypatch, config,
        lambda solver: fBE_LFC.run_serial(config, [1e7, 1e8],
                                          str(tmp_path / "out.dat"), solver=solver))

    assert builds == []
    assert seen == [None, None]


# -- and the answer is the same -----------------------------------------------


def test_a_tabulated_solve_agrees_with_an_adaptive_one():
    """End to end through solve_distribution, which is what the pipeline calls.

    The tolerance is looser than the kernel-level pinning in
    test_collision_tabulation.py because this compares the *solution*: the ODE runs
    at rtol=1e-6 and interpolation error accumulates through the integration.
    """

    f_a = 1e8

    adaptive = fBE_LFC.solve_distribution(f_a, small_config(tabulate=False))

    tabulated_config = small_config(tabulate=True)
    tabulated_config.kernel_tables = fBE_LFC.build_kernel_tables(tabulated_config)
    tabulated = fBE_LFC.solve_distribution(f_a, tabulated_config)

    peak = np.max(np.abs(adaptive))
    np.testing.assert_allclose(tabulated, adaptive, rtol=1e-4, atol=1e-7 * peak)
