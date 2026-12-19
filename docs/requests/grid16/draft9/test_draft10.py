"""Draft 10: the 16 cells already run are unchanged, and the launcher of the 33 cells. Synthetic arrays only.

Draft 9 is read from ../draft9 here, and on siena from the tree's own commit 6391c6c (git show), or from GRID_D9_DIR.
With GRID_ON_SIENA=1 a missing draft 9 fails the test instead of skipping it.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import grid_run as gr
import rule_grid as rg
import test_grid_run as tg

HERE = os.path.dirname(os.path.abspath(__file__))
BASH = shutil.which("bash")
D9_FILES = ("rule_grid.py", "grid_measures.py", "grid_run.py", "bind_siena.py")
D9_MD5 = {"rule_grid.py": "9520b0db6ef7ca69794e67cc66362363", "grid_measures.py": "f5017102cebcb58a03490684d5267ca8",
          "grid_run.py": "2405139308990778336612720b766fda", "bind_siena.py": "aa982b52aaa13991dff7ca21387692c8"}


def _draft9_dir(tmp_path):
    """A folder holding draft 9's four Python files, each checked against draft 9's MD5SUMS.txt."""
    cands = [os.environ.get("GRID_D9_DIR"), os.path.join(HERE, "..", "draft9")]
    for c in cands:
        if c and all(os.path.exists(os.path.join(c, f)) for f in D9_FILES):
            d = c
            break
    else:
        d = str(tmp_path / "d9")
        os.makedirs(d, exist_ok=True)
        for f in D9_FILES:
            r = subprocess.run(["git", "-C", HERE, "show", f"{gr.DRAFT9_TREE_COMMIT}:./{f}"], capture_output=True)
            if r.returncode != 0:
                if os.environ.get("GRID_ON_SIENA") == "1":
                    pytest.fail(f"draft 9's {f} is not in this tree at {gr.DRAFT9_TREE_COMMIT}")
                pytest.skip("draft 9 is not available here")
            open(os.path.join(d, f), "wb").write(r.stdout)
    for f in D9_FILES:
        assert gr.md5(os.path.join(d, f)) == D9_MD5[f], f"{f} is not draft 9's"
    return d


# ---------------------------------------------------------------- the 16 cells: rules and seeds
def test_same16_truths_and_draws_equal_draft9(tmp_path):
    rg9 = gr.load_rule_grid_at(path=os.path.join(_draft9_dir(tmp_path), "rule_grid.py"))
    assert rg9 is not rg and [c.name for c in rg9.CELLS16] == [c.name for c in rg.CELLS16]
    inp, _ = tg._with_test_images()                      # context rows outside the validation set, as on siena
    res = gr.same16(inp, rg9, replicates=range(5))
    assert res["passed"], res
    assert res["cells"] == 16 and res["arrays"] == 16 * len(inp.trials) * 4
    assert res["draw_arrays"] == len(inp.trials) * 5 * 3 and not res["draws_differing"]


def test_same16_sees_a_change(tmp_path):
    rg9 = gr.load_rule_grid_at(path=os.path.join(_draft9_dir(tmp_path), "rule_grid.py"))
    inp, _ = tg._with_test_images()
    old = rg9.half_response
    rg9.half_response = lambda c, v, t, lv: old(c, v, t, lv) + (1e-15 if lv == "S2" else 0.0)
    res = gr.same16(inp, rg9, replicates=[0])
    assert not res["passed"] and all(":" in d and "S2" in d for d in res["differing"])
    rg9.half_response = old
    rg9._open_uniform = lambda rng, n: np.full(n, 0.5)
    res = gr.same16(inp, rg9, replicates=[0])
    assert not res["passed"] and res["draws_differing"]


_RUN = r'''
import json, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(1, sys.argv[3])
import numpy as np
import grid_run as gr, rule_grid as rg
import test_grid_run as tg
inp, _ = tg._with_test_images()
inp.nmf = lambda k, rest, t: (inp.cov[rest] * 1.01, inp.cov[t] * 1.01)
rows = gr.run_cells(inp, rg.CELLS16, tg.registry(), replicates=[0, 1], seed=0, log=lambda *_: None)
assert gr.__file__.startswith(sys.argv[1]), gr.__file__
json.dump(rows, open(sys.argv[2], "w"))
'''


def test_the_16_cells_give_draft9s_rows_bit_for_bit(tmp_path):
    """The whole cell path (truths, draws, fits with stand-in learners, the measures of every row) of the 16 cells
    in draft 9 and in draft 10, each in its own process: every row equal."""
    d9 = _draft9_dir(tmp_path)
    tests = tmp_path / "tests"
    tests.mkdir()
    shutil.copy(os.path.join(HERE, "test_grid_run.py"), tests / "test_grid_run.py")
    script = tmp_path / "run.py"
    script.write_text(_RUN)
    out = {}
    for name, code in (("d9", d9), ("d10", HERE)):
        p = tmp_path / f"{name}.json"
        r = subprocess.run([sys.executable, str(script), os.path.abspath(code), str(p), str(tests)],
                           capture_output=True, text=True, cwd=str(tmp_path))
        assert r.returncode == 0, r.stderr[-2000:]
        out[name] = json.load(open(p))
    assert len(out["d9"]) == len(out["d10"]) > 1000
    assert out["d9"] == out["d10"]


# ---------------------------------------------------------------- the launcher of the 33 cells
def test_launcher33_names_exactly_the_33_cells():
    txt = open(os.path.join(HERE, "grid33_launch.sh"), encoding="utf-8").read()
    block = txt.split('CELLS33="')[1].split('"')[0].replace("\\\n", " ")
    assert block.split() == [c.name for c in rg.CELLS33]
    code = txt.split('CODE="')[1].split('"')[0].split()
    assert sorted(code) == sorted(gr.CODE_FILES)


@pytest.fixture()
def tree(tmp_path):
    if shutil.which("git") is None or BASH is None:
        pytest.skip("git or bash missing")
    d = tmp_path / "tree"
    d.mkdir()
    for f in gr.CODE_FILES:
        shutil.copy(os.path.join(HERE, f), d / f)
    g = lambda *a: subprocess.run(["git", "-C", str(d), "-c", "user.email=a@b", "-c", "user.name=t", *a],
                                  capture_output=True, text=True)
    g("init", "-q"); g("add", "."); g("commit", "-qm", "draft 10")
    return d


def _o16(tmp_path, commit="6391c6c0123456789abcdef0123456789abcdef0", R=3):
    o16 = tmp_path / "out16"
    o16.mkdir(exist_ok=True)
    json.dump({"commit": commit, "seed": 0, "R": R}, open(o16 / "R.json", "w"))
    return o16


def _launch(tree, env):
    return subprocess.run([BASH, (tree / "grid33_launch.sh").as_posix()], capture_output=True, text=True,
                          env=dict(os.environ, **env))


def test_launcher33_dry_run_reads_r_from_the_16_cells_run(tree, tmp_path):
    o16 = _o16(tmp_path)
    for phase in ("cpu", "gpu"):
        r = _launch(tree, dict(PHASE=phase, O=str(tmp_path / "out33"), O16=str(o16), DRY_RUN="1"))
        assert r.returncode == 0, r.stderr
        assert "R = 3" in r.stdout
    assert "C-discrete-bin" in r.stdout and "anchor_gate" in r.stdout
    rec = open(tmp_path / "out33" / "logs" / "launch_provenance.txt").read()
    head = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head in rec and "coverage_score_rule.py" in rec and "grid33_launch.sh" in rec


def test_launcher33_refuses(tree, tmp_path):
    env = dict(PHASE="cpu", O=str(tmp_path / "out33"), DRY_RUN="1")
    bad = _launch(tree, dict(env, O16=str(_o16(tmp_path, commit="abcdef0"))))           # R from another commit
    assert bad.returncode == 1 and "R could not be read" in bad.stderr
    bad = _launch(tree, dict(env, O16=str(_o16(tmp_path, R=2))))                        # R outside 3..10
    assert bad.returncode == 1
    o16 = _o16(tmp_path)
    same = _launch(tree, dict(env, O16=str(o16), O=str(o16)))                          # the 16 cells' folder
    assert same.returncode == 1 and "same folder" in same.stderr
    with open(tree / "coverage_score_rule.py", "a") as fh:
        fh.write("\n# change\n")
    dirty = _launch(tree, dict(env, O16=str(o16)))
    assert dirty.returncode == 1 and "local changes" in dirty.stderr


def test_launcher33_refuses_uncommitted_rule_module(tree, tmp_path):
    g = lambda *a: subprocess.run(["git", "-C", str(tree), "-c", "user.email=a@b", "-c", "user.name=t", *a],
                                  capture_output=True, text=True)
    g("rm", "-q", "--cached", "coverage_score_rule.py"); g("commit", "-qm", "untrack")
    r = _launch(tree, dict(PHASE="cpu", O=str(tmp_path / "o"), O16=str(_o16(tmp_path)), DRY_RUN="1"))
    assert r.returncode == 1 and "not committed" in r.stderr


# ---------------------------------------------------------------- tables of the 49 cells, two commits named
def test_tables49_join_the_16_cells_of_their_own_commit(tree, tmp_path):
    inp = tg.synthetic(seed=12)
    s16 = {"commit": "6391c6c" + "0" * 33, "code_md5": {}, "seed": 0, "final_continuous": "no", "inputs": {}}
    o16, o33 = tmp_path / "o16", tmp_path / "o33"
    gr.run_cell_files(inp, [rg.CELL_BY_NAME["H-S1-T5-bin"]], tg.registry(), [0, 1], 0, str(o16), False, s16,
                      log=lambda *_: None)
    head = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    gr.run_cell_files(inp, [rg.CELL_BY_NAME["H-S1-T5-cont"]], tg.registry(), [0, 1], 0, str(o33), False,
                      dict(s16, commit=head), log=lambda *_: None)
    run = lambda *a: subprocess.run([sys.executable, str(tree / "grid_run.py"), "--stage", "tables", "--out", str(o33),
                                     *a], capture_output=True, text=True, cwd=str(tree))
    r = run()
    assert r.returncode == 0, r.stderr[-2000:]
    assert set(pd.read_csv(o33 / "tables" / "trials.csv").cell) == {"H-S1-T5-cont"}
    r = run("--cells16-dir", str(o16), "--cells16-commit", "6391c6c")
    assert r.returncode == 0, r.stderr[-2000:]
    assert set(pd.read_csv(o33 / "tables49" / "trials.csv").cell) == {"H-S1-T5-bin", "H-S1-T5-cont"}
    prov = json.load(open(o33 / "tables49" / "provenance_tables.json"))
    assert prov["commits"] == {"cells33": head, "cells16": s16["commit"]}
    bad = run("--cells16-dir", str(o16), "--cells16-commit", "abcdef0")
    assert bad.returncode != 0 and "not from abcdef0" in bad.stderr
    # ONLY_C=1 later: a third folder of another named commit joins (here standing for the C cells' folder)
    o3 = tmp_path / "o3"
    gr.run_cell_files(inp, [rg.CELL_BY_NAME["N-cont"]], tg.registry(), [0, 1], 0, str(o3), False,
                      dict(s16, commit="c" * 40), log=lambda *_: None)
    r = run("--cells16-dir", str(o16), "--cells16-commit", "6391c6c", "--join", str(o3), "ccccccc")
    assert r.returncode == 0, r.stderr[-2000:]
    assert set(pd.read_csv(o33 / "tables49" / "trials.csv").cell) == {"H-S1-T5-bin", "H-S1-T5-cont", "N-cont"}
    assert json.load(open(o33 / "tables49" / "provenance_tables.json"))["commits"]["join1"] == "c" * 40
    dup = run("--cells16-dir", str(o16), "--cells16-commit", "6391c6c", "--join", str(o16), "6391c6c")
    assert dup.returncode != 0 and "two folders" in dup.stderr


# ---------------------------------------------------------------- rungs a and e shared with the 16 cells' run
def test_rungs_a_and_e_come_from_the_16_cells_run(tmp_path):
    """Protocol 2.2: rungs a and e are computed once per rule and shared by the two outcome types. A continuous cell
    whose binary twin ran among the 16 takes its outcome-free rows from that run, refits none, and stops if the run's
    inputs differ."""
    inp = tg.synthetic(seed=13)
    s16 = {"commit": "6391c6c" + "0" * 33, "code_md5": {"a": "1"}, "seed": 0, "final_continuous": "no",
           "inputs": {"x": "md5"}, "unverified_bindings": ["risk_model"]}
    o16, o33 = tmp_path / "o16", tmp_path / "o33"
    gr.run_cell_files(inp, [rg.CELL_BY_NAME["H-S1-T5-bin"]], tg.registry(), [0, 1], 0, str(o16), False, s16,
                      log=lambda *_: None)
    s33 = dict(s16, commit="d10" + "0" * 37, code_md5={"a": "2"})
    fits = {}
    gr.run_cell_files(inp, [rg.CELL_BY_NAME["H-S1-T5-cont"]], tg.registry(), [0, 1], 0, str(o33), False, s33, fits,
                      log=lambda *_: None, free_from=str(o16), free_from_commit="6391c6c")
    assert not {"M-a", "M-a'", "M-e", "M-eN"} & set(fits) and fits["M-f1"] > 0
    a = pd.read_csv(o16 / "cells" / "H-S1-T5-bin_r0-1.csv.gz")
    b = pd.read_csv(o33 / "cells" / "H-S1-T5-cont_r0-1.csv.gz")
    for e in ("M-0", "M-a", "M-a'", "M-e", "M-eN"):
        assert np.array_equal(a[a.estimator == e].pehe.to_numpy(), b[b.estimator == e].pehe.to_numpy()), e
    rec = json.load(open(o33 / "cells" / "H-S1-T5-cont_r0-1.json"))
    assert rec["free_from"]["commit"] == s16["commit"] and len(rec["free_from"]["md5"]) == 32
    assert not (o33 / "free" / "H-S1-T5_grid.csv.gz").exists()
    # a restart skips the cell with the same settings
    fits2 = {}
    gr.run_cell_files(inp, [rg.CELL_BY_NAME["H-S1-T5-cont"]], tg.registry(), [0, 1], 0, str(o33), False, s33, fits2,
                      log=lambda *_: None, free_from=str(o16), free_from_commit="6391c6c")
    assert fits2 == {}
    # other inputs, or another commit: stop
    for bad, commit in ((dict(s33, inputs={"x": "other"}), "6391c6c"), (s33, "abcdef0")):
        with pytest.raises(SystemExit):
            gr.run_cell_files(inp, [rg.CELL_BY_NAME["H-S1-T5-cont"]], tg.registry(), [0, 1], 0, str(tmp_path / "o3"),
                              False, bad, log=lambda *_: None, free_from=str(o16), free_from_commit=commit)
    # a rule new in the 33 fits its own rungs
    fits3 = {}
    gr.run_cell_files(inp, [rg.CELL_BY_NAME["H-S2-T3-bin"]], tg.registry(), [0], 0, str(o33), False, s33, fits3,
                      log=lambda *_: None, free_from=str(o16), free_from_commit="6391c6c")
    assert fits3["M-e"] > 0


# ---------------------------------------------------------------- the GPU loop, with a stand-in python
_FAKE = r"""#!/bin/bash
if [ "$1" != "grid_run.py" ]; then exec "@REAL@" "$@"; fi
shift
st=""; out=""; cells=""; reps=""
while [ $# -gt 0 ]; do
  case "$1" in --stage) st="$2"; shift;; --out) out="$2"; shift;; --cells) cells="$2"; shift;; --replicates) reps="$2"; shift;; esac
  shift
done
echo "$st $cells" >> "@LOG@"
commit="$(git rev-parse HEAD)"
case "$st" in
  anchor_gate) printf '{"commit": "%s", "anchor_gate": {"passed": true}}' "$commit" > "$out/provenance_anchor_gate.json";;
  cells) mkdir -p "$out/cells"; echo "$cells" | gzip > "$out/cells/${cells}_r0-$((reps - 1)).csv.gz"
         printf '{"timing_s": {"%s": 7}}' "$cells" >"$out/provenance_cells_${cells}_r0-$((reps - 1)).json";;
  tables) :;;
  *) echo "unexpected stage $st" >&2; exit 1;;
esac
"""


def test_launcher33_gpu_loop_one_cell_per_process_and_restart(tree, tmp_path):
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    log = tmp_path / "calls.txt"
    (venv / "python").write_text(_FAKE.replace("@REAL@", sys.executable.replace("\\", "/")).replace(
        "@LOG@", log.as_posix()), newline=chr(10))
    os.chmod(venv / "python", 0o755)
    o16 = _o16(tmp_path)
    (o16 / "cells").mkdir()
    json.dump({"final_continuous": "no"}, open(o16 / "cells" / "H-S0-T5-bin_r0-4.json", "w"))
    o33 = tmp_path / "out33"
    o33.mkdir()
    head = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({"commit": head, "same16": {"passed": True}}, open(o33 / "same16.json", "w"))
    env = dict(PHASE="gpu", O=str(o33), O16=str(o16), VENV=str(tmp_path / "venv"), SRC=str(tree), IMAGES="i",
               ATLAS="a", GROUPS_FILE="g", L0="l", COV="c", RULE="r", CKPT0="0", CKPT1="1", CKPT2="2", FINAL_CONT="no")
    r = _launch(tree, env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "WITHOUT the C cells" in r.stdout
    calls = [l.split() for l in open(log).read().splitlines()]
    assert calls[0] == ["anchor_gate"] and calls[-2:] == [["tables"], ["tables"]]
    cell_calls = [c[1] for c in calls if c[0] == "cells"]
    assert cell_calls == [c.name for c in rg.CELLS33 if c.structure != "C"]          # one process per cell, in order
    rep = pd.read_csv(o33 / "logs" / "cell_report.tsv", sep=chr(9))
    assert list(rep.cell) == cell_calls and (rep.status == "ran").all() and (rep.R == 3).all()
    assert rep.md5.str.len().eq(32).all() and (rep.commit == head).all()
    # a restart runs nothing again and reports nothing twice
    open(log, "w").close()
    assert _launch(tree, env).returncode == 0
    assert [l.split()[0] for l in open(log).read().splitlines()] == ["anchor_gate", "tables", "tables"]
    assert len(pd.read_csv(o33 / "logs" / "cell_report.tsv", sep=chr(9))) == 30
    # a cell written before a stop that killed its report line: reported once, with its recorded time
    os.remove(o33 / "logs" / "cell_report.tsv")
    assert _launch(tree, env).returncode == 0
    rep2 = pd.read_csv(o33 / "logs" / "cell_report.tsv", sep=chr(9))
    assert len(rep2) == 30 and (rep2.wall_s == 7).all() and (rep2.status == "ran before a restart").all()
    # FINAL_CONT must be the 16 cells' run's
    bad = _launch(tree, dict(env, FINAL_CONT="yes"))
    assert bad.returncode == 1 and "FINAL_CONT differs" in bad.stderr


def test_draft10_files_use_unix_line_endings():
    for f in gr.CODE_FILES + ("test_coverage_score_rule.py", "test_draft10.py"):
        assert bytes([13]) not in open(os.path.join(HERE, f), "rb").read(), f
