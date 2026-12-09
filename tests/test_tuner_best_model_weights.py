"""``PINNTunerBase._load_trained_best`` must return trained weights.

Regression test: the tuner used to return
``hypermodel.build(best_hps)``, a fresh unbuilt model that could
neither be saved nor used for prediction.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("keras_tuner")

import tensorflow as tf  # noqa: E402

from geoprior.models.forecast_tuner._base_tuner import (  # noqa: E402
    PINNTunerBase,
)


class _DictModel(tf.keras.Model):
    """Subclassed model with dict inputs (no build_from_config)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dense = tf.keras.layers.Dense(1)

    def call(self, inputs, training=False):
        return self.dense(inputs["x"])


def _fake_tuner(ckpt):
    trial = SimpleNamespace(trial_id="t0")

    def _broken(num_models=1):
        raise ValueError("build_from_config unsupported")

    return SimpleNamespace(
        get_best_models=_broken,
        hypermodel=SimpleNamespace(build=lambda hp: _DictModel()),
        oracle=SimpleNamespace(get_best_trials=lambda n: [trial]),
        _get_checkpoint_fname=lambda tid: ckpt,
    )


def test_fallback_restores_checkpoint(tmp_path):
    x = {"x": np.ones((4, 3), dtype="float32")}
    trained = _DictModel()
    trained(x)
    trained.dense.kernel.assign(np.full((3, 1), 2.5, "float32"))
    ckpt = str(tmp_path / "checkpoint.weights.h5")
    trained.save_weights(ckpt)

    ds = tf.data.Dataset.from_tensor_slices(
        (x, np.zeros((4, 1), "float32"))
    ).batch(2)
    obj = SimpleNamespace(
        tuner_=_fake_tuner(ckpt), best_hps_=None
    )
    model = PINNTunerBase._load_trained_best(obj, ds)

    assert model.built
    np.testing.assert_allclose(
        model.dense.kernel.numpy(), 2.5
    )


def test_missing_checkpoint_raises(tmp_path):
    x = {"x": np.ones((2, 3), dtype="float32")}
    ds = tf.data.Dataset.from_tensor_slices(
        (x, np.zeros((2, 1), "float32"))
    ).batch(2)
    obj = SimpleNamespace(
        tuner_=_fake_tuner(str(tmp_path / "missing.weights.h5")),
        best_hps_=None,
    )
    with pytest.raises(RuntimeError, match="trained weights"):
        PINNTunerBase._load_trained_best(obj, ds)
