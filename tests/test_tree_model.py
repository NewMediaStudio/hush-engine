"""The engine reads its trained models itself. LightGBM is only here to compare with."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from hush_engine.detectors import tree_model
from hush_engine.detectors.feature_extractor import FEATURE_NAMES, extract_features_with_context, features_to_matrix

MODELS = sorted((Path(tree_model.__file__).parent.parent / "models/lgbm").glob("*.txt"))
TEXT = """Dear Maria Gonzalez, your order 4452-88 ships to 14 Harbour Road, Galway on 3 March 2026.
Questions? Call (416) 555-0137 or write to siobhan.keane@example.com. Regards, Northwind Traders Ltd."""


def rows(model):
    """Real tokens, and values on, just under and just over the model's own thresholds, with gaps."""
    real = np.array([[f.get(n, 0) for n in FEATURE_NAMES] for f in features_to_matrix(extract_features_with_context(TEXT))], dtype=float)
    chance = np.random.default_rng(16)
    edges = chance.choice(model._threshold, (3000, len(FEATURE_NAMES)))
    moved = chance.integers(0, 3, edges.shape)
    edges = np.where(moved == 0, edges, np.nextafter(edges, np.where(moved == 1, np.inf, -np.inf)))
    for value in (np.nan, np.inf, -np.inf, 0.0, 1e-36):
        edges[chance.random(edges.shape) < 0.05] = value
    return np.vstack([real, edges])


def test_all_models_are_there():
    assert [p.name.split("_classifier")[0] for p in MODELS] == ["address", "date_time", "location", "organization", "person"]


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_same_answers_as_lightgbm(path, tmp_path):
    if not find_spec("lightgbm"):
        pytest.skip("lightgbm is not installed")
    model = tree_model.TreeModel(path)
    x = rows(model)
    np.save(tmp_path / "rows.npy", x)
    # In a process of its own: next to torch, LightGBM can crash
    out = run(f"""
import lightgbm, numpy
answers = lightgbm.Booster(model_file={str(path)!r}).predict(numpy.load({str(tmp_path / "rows.npy")!r}))
numpy.save({str(tmp_path / "answers.npy")!r}, answers)
""")
    assert out.returncode == 0, out.stderr[-2000:]
    expected = np.load(tmp_path / "answers.npy")
    assert np.ptp(expected) > 0.5       # the rows reach both sure and unsure answers
    np.testing.assert_allclose(model.predict(x), expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(np.concatenate([model.predict(x[i:i + 1]) for i in range(50)]), model.predict(x[:50]))
    assert model.predict(x[:0]).shape == (0,)


@pytest.mark.parametrize("old, new", [("decision_type=2", "decision_type=10"), ("num_cat=0", "num_cat=1"), ("is_linear=0", "is_linear=1"),
                                      ("objective=binary", "objective=regression"), ("num_class=1", "num_class=3"), ("Tree=199", "Forest=199"),
                                      ("left_child=1 ", "left_child=")])
def test_other_kinds_of_model_are_refused(tmp_path, old, new):
    text = (MODELS[0]).read_text()
    assert old in text
    (tmp_path / "model.txt").write_text(text.replace(old, new))
    with pytest.raises(ValueError):
        tree_model.TreeModel(tmp_path / "model.txt")


SCAN = f"""
import sys
from hush_engine.detectors import company_verifier, lgbm_ner, person_recognizer
from hush_engine.detectors.address_verifier import AddressVerifier
from hush_engine.detectors.pii_detector import PIIDetector
found = {{e.text for e in PIIDetector().analyze_text({TEXT!r})}}
assert "Maria Gonzalez" in found, found
assert person_recognizer.LGBM_AVAILABLE and company_verifier.CompanyVerifier().load() and AddressVerifier().load()
"""


def run(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)


def test_a_scan_works_without_lightgbm():
    out = run("import sys; sys.modules['lightgbm'] = None" + SCAN)
    assert out.returncode == 0, out.stderr[-2000:]


def test_a_scan_does_not_load_lightgbm():
    out = run(SCAN + "assert 'lightgbm' not in sys.modules")
    assert out.returncode == 0, out.stderr[-2000:]


def test_torch_answers_after_a_scan():
    """This hung in the Privacy Filter's first layer while LightGBM was loaded (#16). `run` has a time limit."""
    pytest.importorskip("torch")
    out = run(SCAN + """
import torch
with torch.inference_mode():
    for kind in (torch.bfloat16, torch.float32):
        assert torch.nn.Linear(640, 640, dtype=kind)(torch.ones(1, 512, 640, dtype=kind)).shape == (1, 512, 640)
print("torch answered")
""")
    assert out.returncode == 0 and "torch answered" in out.stdout, out.stderr[-2000:]
