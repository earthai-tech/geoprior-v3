"""Regression tests for ``SubsNetTuner.build`` parameter routing.

Compile-time settings (``loss_weights``, physics weights) given
as fixed parameters must reach ``compile``, never the model
constructor: Keras rejects unknown constructor kwargs.
"""

from __future__ import annotations

import pytest

pytest.importorskip("keras_tuner")

from keras_tuner import HyperParameters  # noqa: E402

from geoprior.models.forecast_tuner._geoprior_tuner import (  # noqa: E402
    SubsNetTuner,
)


class _RecordingModel:
    """Stand-in model that records constructor and compile args."""

    seen_init: dict = {}
    seen_compile: dict = {}

    def __init__(self, quantiles=None, embed_dim=8, **kwargs):
        if kwargs:
            raise ValueError(
                f"Unrecognized keyword arguments: {kwargs}"
            )
        type(self).seen_init = {
            "quantiles": quantiles,
            "embed_dim": embed_dim,
        }

    def compile(self, optimizer=None, loss=None, metrics=None,
                loss_weights=None, lambda_gw=None, **kwargs):
        type(self).seen_compile = {
            "loss_weights": loss_weights,
            "lambda_gw": lambda_gw,
        }


def test_fixed_compile_params_skip_constructor():
    tuner = SubsNetTuner(
        fixed_params={
            "embed_dim": 16,
            "loss_weights": {"subs_pred": 1.0, "gwl_pred": 0.3},
            "lambda_gw": 0.25,
        },
        search_space={},
        _logger=lambda *_: None,
    )
    tuner.model_class = _RecordingModel
    tuner.build(HyperParameters())

    assert _RecordingModel.seen_init["embed_dim"] == 16
    assert _RecordingModel.seen_compile["loss_weights"] == {
        "subs_pred": 1.0,
        "gwl_pred": 0.3,
    }
    assert _RecordingModel.seen_compile["lambda_gw"] == 0.25
