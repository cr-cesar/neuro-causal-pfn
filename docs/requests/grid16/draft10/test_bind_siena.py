"""Tests of draft 3's additions to bind_siena.py, with a stub regressor (no TabPFN, no siena file)."""
import hashlib
import os

import numpy as np
import pytest

import bind_siena as bs


class StubRegressor:
    """Predicts X @ coef + intercept, with coef fixed: the last column (W) weighs 10, the others 1. It keeps the
    rows it was fitted on, so the tests can see what each learner passed."""
    fitted = []

    def fit(self, X, y):
        self.X, self.y = np.asarray(X), np.asarray(y)
        self.mean = float(np.mean(y))
        StubRegressor.fitted.append(self)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self.mean + X[:, :-1].sum(axis=1) + 10.0 * X[:, -1]


@pytest.fixture()
def stub(monkeypatch):
    StubRegressor.fitted = []
    monkeypatch.setattr(bs, "_make_regressor", lambda: StubRegressor())
    return StubRegressor


def _data(n=12, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    W = np.tile([1, 0], n // 2)
    Y = rng.normal(size=n)
    Xte = rng.normal(size=(5, d))
    return X, W, Y, Xte


def test_continuous_s_learner_puts_w_last_and_returns_p1_then_p0(stub):
    X, W, Y, Xte = _data()
    p1, p0 = bs.BIND["s_learner"](X, W, Y, Xte, "cont")
    (m,) = stub.fitted
    assert m.X.shape == (12, 4)
    np.testing.assert_array_equal(m.X[:, -1], W)
    np.testing.assert_allclose(m.X[:, :3], X.astype(np.float32))
    # the stub adds 10 x W: p1 is predicted at W = 1, p0 at W = 0
    np.testing.assert_allclose(p1 - p0, 10.0, rtol=1e-6)
    assert p1.dtype == np.float64 and p0.dtype == np.float64


def test_continuous_t_learner_fits_each_arm_and_returns_p1_then_p0(stub):
    X, W, Y, Xte = _data()
    p1, p0 = bs.BIND["t_learner"](X, W, Y, Xte, "cont")
    m1, m0 = stub.fitted
    np.testing.assert_allclose(m1.y, Y[W == 1])
    np.testing.assert_allclose(m0.y, Y[W == 0])
    # the stub's prediction differs only by the arm's mean outcome
    np.testing.assert_allclose(p1 - p0, Y[W == 1].mean() - Y[W == 0].mean(), rtol=1e-5)


def test_constant_outcomes_are_returned_as_is(stub):
    X, W, _, Xte = _data()
    p1, p0 = bs.BIND["s_learner"](X, W, np.full(12, 0.3), Xte, "cont")
    np.testing.assert_array_equal(p1, 0.3)
    np.testing.assert_array_equal(p0, 0.3)
    Y = np.where(W == 1, 0.7, np.arange(12.0))
    p1, p0 = bs.BIND["t_learner"](X, W, Y, Xte, "cont")
    np.testing.assert_array_equal(p1, 0.7)                 # constant arm, no fit
    assert len(stub.fitted) == 1                           # only arm 0 was fitted
    p1, p0 = bs.BIND["t_learner"](X, np.ones(12, int), np.arange(12.0), Xte, "cont")
    np.testing.assert_array_equal(p0, 0.0)                 # an empty arm gives 0, as giles_replica


def test_an_unknown_outcome_type_is_refused():
    X, W, Y, Xte = _data()
    with pytest.raises(ValueError):
        bs.BIND["s_learner"](X, W, Y, Xte, "count")


@pytest.mark.parametrize("var", bs.TABPFN_ENV)
def test_the_environment_guard(monkeypatch, var):
    for v in bs.TABPFN_ENV:
        monkeypatch.delenv(v, raising=False)
    bs.env_guard()
    monkeypatch.setenv(var, "8")
    with pytest.raises(SystemExit):
        bs.env_guard()
    with pytest.raises(SystemExit):
        bs.estimators([], False)
    with pytest.raises(SystemExit):
        bs._make_regressor()


def test_md5_pins(tmp_path):
    p = tmp_path / "f.csv"
    p.write_bytes(b"filename,vol\n")
    h = hashlib.md5(b"filename,vol\n").hexdigest()
    assert bs.md5_pin(str(p), h) == h
    assert bs.md5_pin(str(p), h[:12].upper()) == h          # a reported prefix pins too
    with pytest.raises(SystemExit):
        bs.md5_pin(str(p), "0" * 32)


def test_the_pins_hold_siena_values():
    assert bs._LABELS_MD5 == {"receptor": "05dc2e9472084ba46b3c5a282b18abe2",
                              "genetics": "3b45e095a189687930534039b0428bd5"}
    assert bs._CONST_MD5 == "d1a55f9ebade"


def test_risk_model_is_marked_unverified():
    assert "UNVERIFIED" in bs._risk_model.__doc__


# ---------------------------------------------------------------- draft 3, after the second check
def test_continuous_learners_pass_float32(stub):
    X, W, Y, Xte = _data()
    bs.BIND["s_learner"](X, W, Y, Xte, "cont")
    bs.BIND["t_learner"](X, W, Y, Xte, "cont")
    assert all(m.X.dtype == np.float32 for m in stub.fitted)


def test_constant_outcome_arrays_are_not_aliased(stub):
    X, W, _, Xte = _data()
    p1, p0 = bs.BIND["s_learner"](X, W, np.full(12, 0.3), Xte, "cont")
    assert p1 is not p0


def test_binary_learners_call_run1s_forms_with_tabpfn(monkeypatch):
    calls = []

    class FakeGR:
        @staticmethod
        def _fit_predict_one_model(Xtr, W, Y, Xte, name):
            calls.append(("one", Xtr.shape, W.tolist(), Y.tolist(), Xte.shape, name))
            return np.ones(len(Xte)), np.zeros(len(Xte))

        @staticmethod
        def _fit_predict_two_model(Xtr, W, Y, Xte, name):
            calls.append(("two", Xtr.shape, W.tolist(), Y.tolist(), Xte.shape, name))
            return np.full(len(Xte), 0.8), np.full(len(Xte), 0.2)

    monkeypatch.setattr(bs, "_panel_tabpfn", lambda: FakeGR)
    X, W, Y, Xte = _data()
    Yb = (Y > 0).astype(float)
    p1, p0 = bs.BIND["s_learner"](X, W, Yb, Xte, "bin")
    assert (p1 == 1).all() and (p0 == 0).all()
    p1, p0 = bs.BIND["t_learner"](X, W, Yb, Xte, "bin")
    assert (p1 == 0.8).all() and (p0 == 0.2).all()
    assert calls == [("one", (12, 3), W.tolist(), Yb.tolist(), (5, 3), "tabpfn"),
                     ("two", (12, 3), W.tolist(), Yb.tolist(), (5, 3), "tabpfn")]


def test_rung_regressor_scales_on_the_training_side_and_returns_a_constant(monkeypatch):
    import sys
    import types
    seen = {}

    class FakeReg:
        def __init__(self, **kw):
            seen["kw"] = kw

        def fit(self, X, y):
            seen["Xtr"] = np.asarray(X)
            return self

        def predict(self, X):
            seen["Xte"] = np.asarray(X)
            return np.zeros(len(X))

    monkeypatch.setitem(sys.modules, "tabpfn", types.SimpleNamespace(TabPFNRegressor=FakeReg))
    X, _, y, Xte = _data()
    out = bs._tabpfn_reg(X, np.full(12, 0.25), Xte)
    np.testing.assert_array_equal(out, 0.25)
    assert "Xtr" not in seen                                   # a constant target fits nothing
    bs._tabpfn_reg(X, y, Xte)
    np.testing.assert_allclose(seen["Xtr"].mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(seen["Xte"], (Xte - X.mean(0)) / X.std(0))
    assert seen["kw"] == dict(random_state=0, device="auto", n_estimators="auto", ignore_pretraining_limits=True)


def test_short_md5_pins_are_refused(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"x")
    for bad in ("", "d1a55f"):
        with pytest.raises(ValueError):
            bs.md5_pin(str(p), bad)


def test_the_pins_are_checked_on_the_files_read(monkeypatch):
    seen = []

    def fake_pin(path, expected):
        seen.append((path, expected))
        raise SystemExit("stop")

    monkeypatch.setattr(bs, "md5_pin", fake_pin)
    monkeypatch.setattr(bs, "_CONST", {})
    monkeypatch.setattr(bs, "_DRAWS", {})
    X, W, Y, Xte = _data()
    with pytest.raises(SystemExit):
        bs._risk_model(X, W, (Y > 0).astype(float), Xte)
    with pytest.raises(SystemExit):
        bs._run1_draws("genetics", "hearing", 0, np.arange(15))
    (c_path, c_md5), (l_path, l_md5) = seen
    assert c_path.endswith("constant_effect.py") and c_md5 == bs._CONST_MD5
    assert l_path == bs._LABELS.format(split="genetics") and l_md5 == bs._LABELS_MD5["genetics"]


def test_risk_folder_is_appended_after_the_installed_packages():
    import inspect
    src = inspect.getsource(bs._risk_model)
    assert "sys.path.append(_B17)" in src and "sys.path.insert" not in src


def test_estimators_carry_the_unverified_bindings():
    est = bs.estimators([], False)
    assert est["unverified"] == ["risk_model"]


def test_an_empty_tabpfn_variable_still_stops(monkeypatch):
    for v in bs.TABPFN_ENV:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("TABPFN_MODEL_PATH", " ")
    with pytest.raises(SystemExit):
        bs.env_guard()


@pytest.mark.skipif(os.environ.get("GRID_ON_SIENA") != "1", reason="siena only: set GRID_ON_SIENA=1 there")
def test_on_siena_every_package_is_installed():
    import grid_run as gr
    v = gr.package_versions()
    assert "not installed" not in (v["scikit-learn"], v["tabpfn"], v["torch"])
