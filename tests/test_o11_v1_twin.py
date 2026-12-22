"""O11, the base encoder's twin (César, 22 Dec 2026): V1's recipe (E13a),
trained only on the maps V6 trains on. The registry entry must be E13a's
unchanged except for the training subset, which names V6."""
from neurocausalpfn.experiments.registry import E13A_PARAMS, get_experiment
from neurocausalpfn.experiments.runner import build_runs

CTX = {"backbone": "resnet", "w_dice": 0.1, "dims": (100, 100), "use_ard": True}


def test_o11_is_e13a_with_v6s_training_maps():
    e13a, o11 = get_experiment("E13a"), get_experiment("O11")
    assert e13a.params == E13A_PARAMS
    assert o11.entry == e13a.entry == "vae"
    p = dict(o11.params)
    assert p.pop("train_subset") == {"labels_of": "V6"}
    assert p == e13a.params
    # V6 exists and chooses its maps by its label columns
    assert get_experiment("V6").params["label_columns"] == ["nihss"]


def test_o11_builds_e13a_s_run_plus_the_subset():
    a = build_runs(get_experiment("E13a"), "full", CTX)
    b = build_runs(get_experiment("O11"), "full", CTX)
    assert len(a) == len(b) == 1 and a[0].kind == b[0].kind == "fusion_vae"
    meta = dict(b[0].meta)
    assert meta.pop("train_subset") == {"labels_of": "V6"}
    assert meta == a[0].meta
    assert b[0].label == "O11"
