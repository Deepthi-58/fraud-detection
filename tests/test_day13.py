"""Day 13 tests: readable reasons for Vesta's masked columns, and the README figures."""
import numpy as np

from src.serving import _describe


def test_masked_columns_get_readable_reasons():
    assert _describe("C1", 195.0) == "195 linked items (count C1, e.g. addresses tied to the card)"
    assert _describe("D1", 0.0) == "card first seen 0 days ago (D1)"
    assert "time gap D15" in _describe("D15", 412.0)
    assert _describe("M6", "F") == "Match check M6: did not match"
    assert _describe("M4", "M2") == "Match check M4: type M2"
    assert _describe("C13", np.nan) == "Linked-items count C13 unknown"


def test_other_features_unchanged():
    assert _describe("uid_n_before", 3.0) == "customer has 3 earlier payments"
    assert _describe("ProductCD", "C") == "Product code: C"


def test_readme_figures_are_written(tmp_path):
    from scripts.make_readme_figures import make_all
    paths = make_all(str(tmp_path))
    assert len(paths) == 5
    assert all((tmp_path / p).stat().st_size > 5000 for p in paths)
