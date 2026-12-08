"""Regression tests for Stage-1 inverse scaling in forecast_utils."""

import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler

from geoprior.utils.forecast_utils import _inverse_with_stage1


@pytest.fixture
def scaler_info():
    rng = np.random.default_rng(0)
    data = rng.uniform(
        [0.0, 10.0], [5.0, 50.0], size=(64, 2)
    )
    scaler = MinMaxScaler().fit(data)
    entry = {
        "scaler": scaler,
        "idx": 1,
        "all_features": ["gwl", "subsidence"],
    }
    return {"subsidence": entry}, scaler


def test_inverse_by_scaler_name(scaler_info):
    info, scaler = scaler_info
    phys = np.array([[12.0], [30.0], [48.0]])
    tmp = np.zeros((3, 2))
    tmp[:, 1] = phys[:, 0]
    scaled = scaler.transform(tmp)[:, 1].reshape(3, 1)

    out = _inverse_with_stage1(
        scaled,
        info,
        target_name="subs_pred",
        scaler_name="subsidence",
    )
    assert out.shape == phys.shape
    np.testing.assert_allclose(out, phys, rtol=1e-5)


def test_falls_back_to_target_name(scaler_info):
    info, _ = scaler_info
    vals = np.array([0.0, 0.5, 1.0])
    out = _inverse_with_stage1(
        vals,
        info,
        target_name="subsidence",
        scaler_name="missing_key",
    )
    assert not np.allclose(out, vals)


def test_passthrough_when_unresolved(scaler_info):
    info, _ = scaler_info
    vals = np.array([0.1, 0.2])
    out = _inverse_with_stage1(
        vals, info, target_name="other", scaler_name=None
    )
    np.testing.assert_array_equal(out, vals)


def test_none_scaler_info_is_identity():
    vals = np.arange(4.0)
    out = _inverse_with_stage1(
        vals, None, target_name="x", scaler_name=None
    )
    np.testing.assert_array_equal(out, vals)
