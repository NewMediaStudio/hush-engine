"""An optional model that is switched on must be used, or the caller must hear that it was not."""

import sys
import traceback
import types

import pytest

from hush_engine import offline
from hush_engine.detection_config import get_config
from hush_engine.detectors import letopis
from hush_engine.detectors import privacy_filter_recognizer as pf


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(offline, "_problems", {})
    monkeypatch.delenv("HUSH_PRIVACY_FILTER_BACKEND", raising=False)


@pytest.fixture
def switched_on(monkeypatch):
    config = get_config()
    monkeypatch.setitem(config.config, "enabled_integrations", {**config.get_enabled_integrations(), "openai_privacy_filter": True, "letopis": True})


def hub(monkeypatch, folder, asked):
    """huggingface_hub, holding a copy without the files that were not needed."""
    def snapshot_download(name, revision=None, local_files_only=False, allow_patterns=None):
        asked.append(allow_patterns)
        if allow_patterns is None:
            raise RuntimeError("the cached snapshot is incomplete")
        return str(folder)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))


def test_a_copy_with_only_the_needed_files_is_used(monkeypatch, tmp_path):
    asked = []
    hub(monkeypatch, tmp_path, asked)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(offline.ModelNotDownloaded):     # the weights are missing
        offline.local_model("openai/privacy-filter", "x", pf.needed_files())
    (tmp_path / "model.safetensors").write_text("x")
    assert offline.local_model("openai/privacy-filter", "x", pf.needed_files()) == str(tmp_path)
    assert asked[-1] == ["*.json", "model.safetensors"]


def test_the_onnx_backend_asks_for_its_own_weights(monkeypatch):
    monkeypatch.setenv("HUSH_PRIVACY_FILTER_BACKEND", "onnx")
    assert pf.needed_files() == ["*.json", "onnx/model_quantized.onnx*"]


def missing(*args, **kwargs):
    raise offline.ModelNotDownloaded("not on this computer")


def test_a_missing_model_gives_a_warning(monkeypatch, switched_on):
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=None))
    monkeypatch.setattr(offline, "local_model", missing)
    monkeypatch.setattr(pf, "_privacy_filter_pipeline", None)
    monkeypatch.setattr(letopis, "_model", None)
    monkeypatch.setattr(letopis, "_failed", False)
    pf._load_privacy_filter()
    assert not letopis.available()
    assert {w["model"] for w in offline.warnings()} == {"openai_privacy_filter", "letopis"}
    get_config().config["enabled_integrations"]["letopis"] = False
    assert [w["model"] for w in offline.warnings()] == ["openai_privacy_filter"]


def test_a_failure_during_a_scan_is_an_error(monkeypatch):
    def broken(text):
        raise ValueError(text)
    monkeypatch.setattr(pf, "PRIVACY_FILTER_AVAILABLE", True)
    monkeypatch.setattr(pf, "_privacy_filter_pipeline", broken)
    name = " ".join(["Maria", "Garcia"])        # in two parts, as a traceback quotes this file
    with pytest.raises(RuntimeError) as failure:
        pf.detect_with_privacy_filter(name)
    # The server logs the whole traceback, so the text may not be in there either
    assert name not in "".join(traceback.format_exception(failure.value))


def test_the_server_passes_warnings_on(monkeypatch, switched_on):
    from hush_engine.rpc_server import RPCServer
    server = RPCServer()
    offline._problems.clear()       # starting it may have tried the models
    monkeypatch.setattr(server, "handle_detect_pii", lambda params: {"detections": []})
    request = {"id": 1, "method": "detectPII", "params": {}}
    assert "warnings" not in server.handle_request(request)
    offline.report("letopis", "not on this computer")
    assert server.handle_request(request)["warnings"] == [{"model": "letopis", "message": "not on this computer"}]


@pytest.mark.parametrize("switch, load", [("gliner", "_load_gliner"), ("flair", "_load_flair"), ("transformers", "_load_transformers_ner")])
def test_a_missing_package_gives_a_warning(monkeypatch, switch, load):
    from hush_engine.detectors import person_recognizer
    for package in ("gliner", "flair", "flair.data", "transformers"):
        monkeypatch.setitem(sys.modules, package, None)         # importing it fails
    for model in ("_gliner_model", "_flair_tagger", "_transformers_ner"):
        monkeypatch.setattr(person_recognizer, model, None)
    getattr(person_recognizer, load)()
    assert "not installed" in offline._problems[switch]
