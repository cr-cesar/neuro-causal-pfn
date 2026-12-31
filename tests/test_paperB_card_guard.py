"""Paper B, 31 Dec 2026: the beachcomber card wait (scripts/paperB/bc_card.sh, run through
``bc_allpool_launch.sh --card-check``) and the POOL=all scoring guard of ``bc_retrain_item.sh``, run in bash with a
fake pgrep, nvidia-smi and ps first on PATH. Nothing touches a GPU or a real flag. POSIX only."""
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts" / "paperB" / "bc_allpool_launch.sh"
ITEM = ROOT / "scripts" / "paperB" / "bc_retrain_item.sh"
pytestmark = pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None,
                                reason="bash scripts: POSIX only")

# call k of the fake pgrep answers line k of $FAKE/pgrep_seq (1: an ncpfold.score process, 0: none, 2: pgrep fails);
# the last line holds after the end. Its arguments are kept in $FAKE/pgrep_args.
FAKE_PGREP = r"""#!/bin/bash
n=$(( $(cat "$FAKE/pgrep_n" 2>/dev/null || echo 0) + 1 )); echo $n > "$FAKE/pgrep_n"
echo "$*" >> "$FAKE/pgrep_args"
v=$(sed -n "${n}p" "$FAKE/pgrep_seq"); [ -n "$v" ] || v=$(tail -1 "$FAKE/pgrep_seq")
case $v in 1) echo 424242; exit 0 ;; 0) exit 1 ;; *) exit 2 ;; esac
"""
# call k of the fake nvidia-smi prints $FAKE/smi_k (or the last one there is); a file holding FAIL makes it fail
FAKE_SMI = r"""#!/bin/bash
n=$(( $(cat "$FAKE/smi_n" 2>/dev/null || echo 0) + 1 )); echo $n > "$FAKE/smi_n"
k=$n; while [ ! -e "$FAKE/smi_$k" ] && [ $k -gt 1 ]; do k=$((k - 1)); done
[ "$(cat "$FAKE/smi_$k")" = FAIL ] && exit 9
cat "$FAKE/smi_$k"
"""
# the fake ps answers "-o comm= -p <pid>" from $FAKE/ps_<pid>
FAKE_PS = r"""#!/bin/bash
pid=${@: -1}; [ -e "$FAKE/ps_$pid" ] && cat "$FAKE/ps_$pid"; exit 0
"""
DESKTOP = "5789, /usr/bin/gnome-shell\n6890, /usr/libexec/xdg-desktop-portal-gnome\n"


def _setup(tmp_path, pgrep_seq, smi, ps=None):
    fake = tmp_path / "fake"
    fake.mkdir()
    for name, body in (("pgrep", FAKE_PGREP), ("nvidia-smi", FAKE_SMI), ("ps", FAKE_PS)):
        (fake / name).write_text(body)
        (fake / name).chmod(0o755)
    (fake / "pgrep_seq").write_text("\n".join(str(v) for v in pgrep_seq) + "\n")
    for k, text in enumerate(smi, 1):
        (fake / f"smi_{k}").write_text(text)
    for pid, comm in (ps or {}).items():
        (fake / f"ps_{pid}").write_text(comm + "\n")
    env = dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}", FAKE=str(fake), B=str(tmp_path),
               OUTROOT=str(tmp_path / "out"), NOT_AFTER="2099-01-01 00:00:00", CARD_POLL="1", CLEAR_GAP="2",
               CARD_HOLD="0")
    return fake, env


def _calls(fake, tool):
    p = fake / f"{tool}_n"
    return int(p.read_text()) if p.exists() else 0


def _card_check(env, timeout=60):
    return subprocess.run(["bash", str(LAUNCH), "--card-check"], env=env, capture_output=True, text=True,
                          timeout=timeout)


def _log(tmp_path):
    return (tmp_path / "out" / "allpool_launch.log").read_text()


def test_waits_while_ncpfold_score_runs_then_for_two_clear_polls(tmp_path):
    fake, env = _setup(tmp_path, [1, 1, 0], [DESKTOP])
    r = _card_check(env)
    log = _log(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "flag set (paperB allpool " in log and "waiting: ncpfold.score running (1 process(es))" in log
    assert "card clear: no ncpfold.score and no python on the card" in log
    assert "flag removed" in log and "card check done" in log
    assert not (tmp_path / "PAPERB_HAS_CARD").exists()
    # two busy polls, then at least two clear polls 2 s apart (1 s between polls)
    assert _calls(fake, "pgrep") >= 4
    args = (fake / "pgrep_args").read_text().splitlines()[0]
    assert args == f"-u {os.getuid()} -f ncpfold[.]score"
    # the desktop processes (not python) never count as busy: nvidia-smi was asked only on the clear polls
    assert _calls(fake, "smi") == _calls(fake, "pgrep") - 2


def test_any_python_on_the_card_counts_however_small(tmp_path):
    # nvidia-smi gives no memory threshold here: a python process of any size is busy, and so is one that nvidia-smi
    # cannot name but ps knows as python
    fake, env = _setup(tmp_path, [0], [DESKTOP + "311405, python\n", DESKTOP + "311406, [Not Found]\n", DESKTOP],
                       ps={311406: "python"})
    r = _card_check(env)
    log = _log(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert log.count("waiting: 1 python process(es) on the card") == 1   # logged once while the reason holds
    assert "card clear" in log
    assert _calls(fake, "smi") >= 4          # two busy polls, then at least two clear ones


def test_a_busy_poll_starts_the_count_again(tmp_path):
    fake, env = _setup(tmp_path, [0, 1, 0], [DESKTOP])
    r = _card_check(env)
    log = _log(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "card busy again: ncpfold.score running (1 process(es)); the count starts again" in log
    assert log.index("card busy again") < log.index("card clear")
    assert _calls(fake, "pgrep") >= 4        # clear, busy, then at least two clear polls


def test_failing_pgrep_or_nvidia_smi_counts_as_busy(tmp_path):
    fake, env = _setup(tmp_path, [2, 0], ["FAIL", DESKTOP])
    r = _card_check(env)
    log = _log(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "waiting: pgrep failed (rc=2)" in log and "waiting: nvidia-smi failed" in log
    assert log.index("nvidia-smi failed") < log.index("card clear")


def test_a_flag_held_by_another_job_is_waited_for_and_never_removed(tmp_path):
    fake, env = _setup(tmp_path, [0], [DESKTOP])
    flag = tmp_path / "PAPERB_HAS_CARD"
    flag.write_text("paperB nullweak otherhost 99\n")
    soon = subprocess.run(["bash", "-c", "TZ=Europe/London date -d '+3 seconds' '+%F %T'"],
                          capture_output=True, text=True).stdout.strip()
    r = _card_check(dict(env, NOT_AFTER=soon))
    log = _log(tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "the card flag is held by another job (paperB nullweak otherhost); waiting for it" in log
    assert "nothing taken" in log and "flag removed" not in log
    assert flag.read_text() == "paperB nullweak otherhost 99\n"
    assert _calls(fake, "pgrep") == 0         # the card itself is not even looked at without the flag


def test_the_flag_is_taken_once_the_other_job_removes_it(tmp_path):
    fake, env = _setup(tmp_path, [0], [DESKTOP])
    flag = tmp_path / "PAPERB_HAS_CARD"
    flag.write_text("paperB nullweak otherhost 99\n")
    p = subprocess.Popen(["bash", str(LAUNCH), "--card-check"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    time.sleep(2.5)
    flag.unlink()
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0, out
    log = _log(tmp_path)
    assert log.index("held by another job") < log.index("flag set (paperB allpool ") < log.index("card clear")
    assert not flag.exists()


def _start_waiting(tmp_path, env):
    """A card check that waits for ever (an ncpfold.score process at every poll), in its own process group."""
    p = subprocess.Popen(["bash", str(LAUNCH), "--card-check"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
    flag, log = tmp_path / "PAPERB_HAS_CARD", tmp_path / "out" / "allpool_launch.log"
    for _ in range(100):
        if flag.exists() and log.exists() and "waiting: ncpfold.score running" in log.read_text():
            return p, flag
        time.sleep(0.1)
    p.kill()
    raise AssertionError("the card check never started waiting")


def test_term_to_the_process_group_removes_our_flag(tmp_path):
    fake, env = _setup(tmp_path, [1], [DESKTOP])
    p, flag = _start_waiting(tmp_path, env)
    assert flag.read_text().startswith("paperB allpool ") and flag.read_text().strip().endswith(str(p.pid))
    os.killpg(p.pid, signal.SIGTERM)
    p.communicate(timeout=30)
    assert p.returncode != 0
    assert not flag.exists() and "flag removed" in _log(tmp_path)


def test_term_leaves_a_flag_that_is_not_ours(tmp_path):
    fake, env = _setup(tmp_path, [1], [DESKTOP])
    p, flag = _start_waiting(tmp_path, env)
    flag.write_text("paperB nullweak otherhost 99\n")     # someone else's TAG now
    os.killpg(p.pid, signal.SIGTERM)
    p.communicate(timeout=30)
    assert flag.read_text() == "paperB nullweak otherhost 99\n"
    assert "flag removed" not in _log(tmp_path)


def _item_env(tmp_path, pool):
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("")
    return dict(os.environ, B=str(tmp_path), VENV=str(tmp_path / "venv"), OUTROOT=str(tmp_path / "out"),
                POOL=pool, NOT_AFTER="2099-01-01 00:00:00")


def test_rt_score_refuses_the_all_maps_network(tmp_path):
    r = subprocess.run(["bash", str(ITEM), "rt-score", "full", "0", "0"], env=_item_env(tmp_path, "all"),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2
    assert "rt-score refused: POOL=all" in r.stderr and "scored only on external images" in r.stderr
    assert list((tmp_path / "out" / "score").iterdir()) == []      # nothing run, nothing written
    assert not (tmp_path / "out" / "logs").exists() or not any((tmp_path / "out" / "logs").iterdir())


def test_rt_score_of_the_kch_networks_is_not_refused(tmp_path):
    r = subprocess.run(["bash", str(ITEM), "rt-score", "full", "0", "0"], env=_item_env(tmp_path, "kch"),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "refused" not in r.stderr
    assert "no checkpoint for full s0" in r.stderr      # it got past the guard to its own checks


def test_the_all_maps_launcher_never_scores():
    text = LAUNCH.read_text()
    assert "rt-score" not in text and "ncpfold.score --" not in text
