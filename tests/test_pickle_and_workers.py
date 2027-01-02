"""Tests for VectorWind pickle serialization and scoped worker pools in Skyborn."""

from __future__ import annotations

import os
import pickle

import numpy as np
import pytest
import skybornbackend
import skybornspharm
from skybornspharm import _spharm_rs

import skyborn
from skyborn.windspharm.standard import VectorWind

_BACKEND_RS = getattr(skybornbackend, "_backend_rs", None)
HAS_SPHARM_PICKLE = "__reduce__" in _spharm_rs.RustSpharmCore.__dict__
HAS_WORKER_CONTROLS = (
    hasattr(skybornbackend, "get_workers")
    and hasattr(skybornbackend, "set_workers")
    and hasattr(skybornspharm, "get_workers")
    and hasattr(skybornspharm, "set_workers")
    and _BACKEND_RS is not None
    and hasattr(_BACKEND_RS, "_active_rayon_threads")
    and hasattr(_spharm_rs, "_active_rayon_threads")
)


def test_top_level_worker_exports_are_declared_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "get_workers" in skyborn.__all__
    assert "set_workers" in skyborn.__all__
    assert skyborn._OBJECT_EXPORTS["get_workers"] == ("skybornbackend", "get_workers")
    assert skyborn._OBJECT_EXPORTS["set_workers"] == ("skybornbackend", "set_workers")

    sentinel_get = object()
    sentinel_set = object()
    orig_get = skyborn.__dict__.pop("get_workers", None)
    orig_set = skyborn.__dict__.pop("set_workers", None)
    try:
        monkeypatch.setattr(skybornbackend, "get_workers", sentinel_get, raising=False)
        monkeypatch.setattr(skybornbackend, "set_workers", sentinel_set, raising=False)

        assert skyborn.get_workers is sentinel_get
        assert skyborn.set_workers is sentinel_set
    finally:
        skyborn.__dict__.pop("get_workers", None)
        skyborn.__dict__.pop("set_workers", None)
        if orig_get is not None:
            skyborn.__dict__["get_workers"] = orig_get
        if orig_set is not None:
            skyborn.__dict__["set_workers"] = orig_set


@pytest.mark.skipif(
    not HAS_SPHARM_PICKLE,
    reason="Requires skyborn-spharm with RustSpharmCore.__reduce__ pickle support",
)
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


@pytest.mark.skipif(
    not HAS_WORKER_CONTROLS,
    reason="Requires skyborn-backend and skyborn-spharm with scoped worker pool support",
)
def test_skyborn_set_workers_controls_spharm_and_backend() -> None:
    from skyborn import get_workers, set_workers
    from skyborn.spharm import (
        get_workers as spharm_get_workers,
        set_workers as spharm_set_workers,
    )
    from skybornbackend._backend_rs import (
        _active_rayon_threads as backend_active_threads,
    )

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
