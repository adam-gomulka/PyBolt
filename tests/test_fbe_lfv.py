"""fBE_LFV.py: the decay scan runs end to end and honours its arguments."""

import numpy as np
import pytest

import fBE_LFV
from PyBolt import axion_grid
from PyBolt.background import SuddenDecayReheating
from PyBolt.cosmology import s_ent


def config_for(*extra):
    args = fBE_LFV.parse_args(["--lepton", "muon", "--ratio", "100",
                               "--output", "unused.dat", "--q_num", "30", *extra])
    return fBE_LFV.build_config(args)


def test_the_run_starts_at_the_requested_temperature():
    config = config_for()

    assert config.x_lin[0] == pytest.approx(1.0 / 100)
    assert config.T_start == pytest.approx(100 * fBE_LFV.DECAYS["muon"][0])


def test_background_arguments_are_used():
    config = config_for("--bg", "sudden", "--t-rh-ratio", "10")

    assert isinstance(config.background, SuddenDecayReheating)


def test_decay_amplitude_matches_the_two_body_formula():
    config = config_for()
    mu = config.m_daughter / config.m_parent

    assert config.msquared_stripped == pytest.approx(
        config.m_parent**4 * (1 - mu**2) ** 2 / 4)


def test_fbe_scan_writes_one_positive_row_per_f(tmp_path):
    output = tmp_path / "sub" / "fa.dat"

    fBE_LFV.main(["--lepton", "muon", "--ratio", "100", "--output", str(output),
                  "--f_num", "2", "--q_num", "30"])

    table = np.loadtxt(output, delimiter=",", ndmin=2)
    assert table.shape == (2, 31)
    assert np.all(table[:, 1:] > 0.0)
    assert axion_grid.read_q_grid_from_file(str(output)) is not None


def test_stronger_coupling_gives_more_axions():
    config = config_for()

    weak = fBE_LFV.solve_decay(1e9, config)
    strong = fBE_LFV.solve_decay(1e7, config)

    assert np.trapezoid(strong, config.q_lin) > np.trapezoid(weak, config.q_lin)


def test_nbe_and_fbe_yields_agree_roughly():
    config = config_for()
    nbe = config_for("--mode", "nbe")
    f_a = 1e8

    q2f = fBE_LFV.solve_decay(f_a, config)
    Y_nbe = fBE_LFV.solve_decay(f_a, nbe)[0]

    # Y = g T^3 / (2 pi^2 s) * integral of q^2 f; g_X = 1.
    T_end = config.m_parent / config.x_lin[-1]
    Y_fbe = np.trapezoid(q2f, config.q_lin) * T_end**3 / (2 * np.pi**2) / s_ent(T_end)

    assert Y_fbe == pytest.approx(Y_nbe, rel=0.2)


@pytest.mark.parametrize("ratio", ["0.01", "0.0", "-5"])
def test_a_start_too_cold_to_reach_x_fin_is_rejected(ratio):
    """1/ratio >= X_FIN would make x_lin decrease and the solver run backwards."""
    with pytest.raises(ValueError, match="t-start-ratio"):
        config_for_ratio(ratio)


def config_for_ratio(ratio):
    args = fBE_LFV.parse_args(["--lepton", "muon", "--ratio", ratio,
                               "--output", "unused.dat"])
    return fBE_LFV.build_config(args)


def test_main_exits_nonzero_when_a_point_fails(tmp_path, monkeypatch):
    def failing(f_a, config):
        raise RuntimeError("integration failed")

    monkeypatch.setattr(fBE_LFV, "solve_decay", failing)

    code = fBE_LFV.main(["--lepton", "muon", "--ratio", "100", "--output",
                         str(tmp_path / "fa.dat"), "--f_num", "2", "--q_num", "30"])

    assert code != 0


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("mode", ["fbe", "nbe"])
def test_the_decay_scan_uses_no_deprecated_api(mode):
    fBE_LFV.solve_decay(1e8, config_for("--mode", mode))
