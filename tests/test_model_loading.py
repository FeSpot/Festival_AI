import pytest

from src import predict
from src.config import MODEL_SCHEMA_VERSION


def test_model_is_loaded_only_once(monkeypatch):
    calls = 0
    bundle = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "pipeline": object(),
    }

    def fake_load(path):
        nonlocal calls
        calls += 1
        return bundle

    predict.load_model.cache_clear()
    monkeypatch.setattr(predict.joblib, "load", fake_load)

    assert predict.load_model() is bundle
    assert predict.load_model() is bundle
    assert calls == 1

    predict.load_model.cache_clear()


def test_old_model_schema_is_rejected(monkeypatch):
    predict.load_model.cache_clear()
    monkeypatch.setattr(
        predict.joblib,
        "load",
        lambda path: {"pipeline": object()},
    )

    with pytest.raises(ValueError, match="모델을 다시 학습"):
        predict.load_model()

    predict.load_model.cache_clear()
