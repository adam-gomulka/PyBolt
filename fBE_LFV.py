#!/usr/bin/env python3
"""Axions from lepton flavour-violating decays, l1 -> l2 + a, over a grid of f_a.

Shares the grid, backgrounds, solver settings and output format with fBE_LFC.py.
"""
import argparse
import os
import sys
from dataclasses import dataclass, field

import numpy as np

import fBE_LFC
from PyBolt import axion_grid
from PyBolt import boltzmann_solver as bz
from PyBolt.processes import DecayToX

from run_layout import DEFAULT_Q_MAX, DEFAULT_Q_MIN, DEFAULT_Q_NUM

# (parent mass, daughter mass) [GeV] for each decaying lepton.
DECAYS = {
    "tau": (1.77686, 0.10565),
    "taon": (1.77686, 0.10565),
    "muon": (0.10565, 0.000511),
    "mu": (0.10565, 0.000511),
}
G_LEPTON = 2.0


@dataclass
class DecayConfig:
    """Everything one solve needs, apart from the value of f_a itself."""

    m_parent: float
    m_daughter: float
    T_start: float
    x_lin: np.ndarray
    q_lin: np.ndarray
    background: object
    mode: str = "fbe"
    solver_options: dict = field(default_factory=lambda: dict(fBE_LFC.SOLVER_OPTIONS))

    @property
    def msquared_stripped(self):
        """|M|^2 of the decay with the 1/f_a^2 coupling removed. [GeV^4]"""
        mu = self.m_daughter / self.m_parent
        return self.m_parent**4 * (1.0 - mu**2) ** 2 / 4.0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Solve for axions from lepton flavour-violating decays over a "
                    "grid of f_a."
    )
    parser.add_argument("--lepton", type=str, required=True, choices=sorted(DECAYS),
                        help="Decaying lepton: tau (tau -> mu a) or muon (mu -> e a)")
    parser.add_argument("--t-start-ratio", "--ratio", dest="ratio", type=float,
                        required=True,
                        help="Starting temperature in units of the parent mass: "
                             "T_start = ratio * m_parent")
    parser.add_argument("--bg", type=str, choices=fBE_LFC.BACKGROUNDS,
                        default="standard",
                        help="Expansion history, as in fBE_LFC.py (default: standard)")
    parser.add_argument("--t-rh-ratio", dest="t_rh", type=float, default=None,
                        help="Reheat temperature in units of the parent mass, "
                             "required by --bg sudden and --bg reheating")
    parser.add_argument("--t-max-ratio", dest="t_max", type=float, default=None,
                        help="Highest bath temperature in units of the parent mass "
                             "(--bg reheating only)")
    parser.add_argument("--mode", type=str, choices=fBE_LFC.MODES, default="fbe",
                        help="fbe: final f(q). nbe: final Y. (default: fbe)")
    parser.add_argument("--output", type=str, required=True,
                        help="Output file; its directory is created if needed")
    parser.add_argument("--f_min", type=float, default=1e7,
                        help="Minimum axion decay constant f_a in GeV (default: 1e7)")
    parser.add_argument("--f_max", type=float, default=1e9,
                        help="Maximum axion decay constant f_a in GeV (default: 1e9)")
    parser.add_argument("--f_num", type=int, default=100,
                        help="Length of the f_a grid (default: 100)")
    parser.add_argument("--q_min", type=float, default=DEFAULT_Q_MIN,
                        help="Lowest q = p/T (default: 1e-2)")
    parser.add_argument("--q_max", type=float, default=DEFAULT_Q_MAX,
                        help="Highest q = p/T (default: 20)")
    parser.add_argument("--q_num", type=int, default=DEFAULT_Q_NUM,
                        help="Number of uniformly spaced q points (default: 250)")
    return parser.parse_args(argv)


def build_config(args):
    """Assemble the run configuration from parsed command-line arguments."""
    m_parent, m_daughter = DECAYS[args.lepton.lower()]
    T_start = args.ratio * m_parent

    return DecayConfig(
        m_parent=m_parent,
        m_daughter=m_daughter,
        T_start=T_start,
        x_lin=np.linspace(m_parent / T_start, fBE_LFC.X_FIN, fBE_LFC.N_X),
        q_lin=np.linspace(args.q_min, args.q_max, args.q_num),
        background=fBE_LFC.build_background(args, m_parent, T_start),
        mode=args.mode,
    )


def solve_decay(f_a, config):
    """Final f(q) (fbe) or [Y] (nbe) for one f_a."""
    model = bz.Model(
        config.m_parent, fBE_LFC.M_DM, fBE_LFC.G_X, fBE_LFC.PARTICLE_TYPE,
        background=config.background,
    )
    model.changeGrid(config.x_lin, config.q_lin)
    decay = DecayToX(config.m_parent, G_LEPTON, 1.0 / f_a, config.m_daughter,
                     config.msquared_stripped)

    if config.mode == "nbe":
        Y = model.solve_nBE(config.x_lin, decay.rate, fBE_LFC.Y0)
        return np.array([Y[-1]])

    model.addCollisionTerm(decay.collisionTerm)
    model.solve_fBE(np.zeros(len(config.q_lin)), config.solver_options)
    return model.getSolution()[-1, :]


def main(argv=None):
    args = parse_args(argv)
    config = build_config(args)
    fBE_LFC.setup_logging()

    print("Starting run for T_start/m_{} = {} (T_start = {:.4e} GeV)".format(
        args.lepton.lower(), args.ratio, config.T_start))

    directory = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(directory, exist_ok=True)

    f_vals = axion_grid.f_grid(args.f_min, args.f_max, args.f_num)
    fBE_LFC.run_serial(config, f_vals, args.output, solver=solve_decay)
    return 0


if __name__ == "__main__":
    sys.exit(main())
