"""Tests for VectorWind pickle serialization and scoped worker pools in Skyborn."""

from __future__ import annotations

import os
import pickle

import numpy as np
import pytest

import skyborn
from skyborn import get_workers, set_workers
from skyborn.spharm import (
    get_workers as spharm_get_workers,
    set_workers as spharm_set_workers,
)
from skyborn.windspharm.standard import VectorWind
from skybornbackend._backend_rs import _active_rayon_threads as backend_active_threads
from skybornspharm import _spharm_rs


@pytest.mark.parametrize("protocol", [4, 5])
@pytest.mark.parametrize("gridtype", ["regular", "gaussian"])
def test_vectorwind_pickle_roundtrip(protocol: int, gridtype: str) -> None:
    rng = np.random.default_rng(2026)
    u = rng.standard_normal((16, 32, 2))
    v = rng.standard_normal((16, 32, 2))

    vw = VectorWind(u, v, gridtype=gridtype)
    vrt_orig = vw.vorticity()
    div_orig = vw.divergence()
    psi_orig = vw.streamfunction()
    chi_orig = vw.velocitypotential()

    payload = pickle.dumps(vw, protocol=protocol)
    restored = pickle.loads(payload)

    np.testing.assert_allclose(restored.vorticity(), vrt_orig, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(restored.divergence(), div_orig, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(restored.streamfunction(), psi_orig, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(
        restored.velocitypotential(), chi_orig, rtol=0.0, atol=1e-13
    )


def test_skyborn_set_workers_controls_spharm_and_backend() -> None:
    assert get_workers is spharm_get_workers
    assert set_workers is spharm_set_workers

    default_n = skyborn.get_workers()
    rng = np.random.default_rng(7)
    u = rng.standard_normal((16, 32))
    v = rng.standard_normal((16, 32))
    vw = VectorWind(u, v, gridtype="gaussian")
    vrt_ref = vw.vorticity()

    with skyborn.set_workers(1):
        assert skyborn.get_workers() == 1
        assert _spharm_rs._active_rayon_threads() == 1
        assert backend_active_threads() == 1
        vrt_w1 = vw.vorticity()

    with skyborn.set_workers(2):
        expected = min(2, max(os.cpu_count() or 1, default_n))
        assert skyborn.get_workers() == 2
        assert _spharm_rs._active_rayon_threads() == expected
        assert backend_active_threads() == expected
        vrt_w2 = vw.vorticity()

    assert skyborn.get_workers() == default_n
    np.testing.assert_allclose(vrt_w1, vrt_ref, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(vrt_w2, vrt_ref, rtol=0.0, atol=1e-13)
