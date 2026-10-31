"""Shared fixtures: one simulated scan per rig (ray tracing + ~60 rendered frames each)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from h713map import sim
from h713map.correspond import Correspondence
from h713map.graycode import GrayCode

PHASE_PERIOD = 16


@dataclass
class Scan:
    rig: sim.Rig
    gray: Correspondence  # Gray code only
    phase: Correspondence  # Gray code + phase-shift refinement (the CLI default)


def _scan(name: str) -> Scan:
    rig = sim.default_rig(name)
    rng = np.random.default_rng(1234)
    gc_plain = GrayCode(*rig.projector.size)
    gc_phase = GrayCode(*rig.projector.size, phase_period=PHASE_PERIOD)
    dec_plain, dec_phase = gc_plain.decoder(), gc_phase.decoder()
    for i in range(len(gc_phase)):
        img = rig.render(gc_phase.pattern(i), rng)  # one capture feeds both decoders
        dec_phase.feed(img)
        if i < len(gc_plain):
            dec_plain.feed(img)
    return Scan(rig, dec_plain.result(), dec_phase.result())


_cache: dict[str, Scan] = {}


def get_scan(name: str) -> Scan:
    if name not in _cache:
        _cache[name] = _scan(name)
    return _cache[name]


@pytest.fixture(params=sim.RIGS, scope="session")
def scan(request) -> Scan:
    return get_scan(request.param)


@pytest.fixture(scope="session")
def offset_scan() -> Scan:
    return get_scan("offset")


def decode_errors(rig: sim.Rig, corr: Correspondence):
    """(coverage of lit pixels, per-pixel errors in projector px) against the simulator's truth."""
    gt = rig.ground_truth
    lit = rig.gt_lit()
    sel = corr.mask & lit
    err = np.hypot(corr.proj_x - gt.map_u, corr.proj_y - gt.map_v)[sel]
    return sel.sum() / lit.sum(), err
