from src import predict


def test_model_is_loaded_only_once(monkeypatch):
    calls = 0
    bundle = {"pipeline": object()}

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
