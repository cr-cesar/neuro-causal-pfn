# Paper B, 31 Dec 2026: the beachcomber card protocol, sourced by bc_allpool_launch.sh (and by its tests).
#
# take_card creates the flag FLAG atomically (set -C) with this job's TAG (host and PID in it), so Paper A's runners
# start nothing new; a flag held by anyone else is waited for and never touched. With the flag held, it waits until
# the card is clear at two consecutive polls at least CLEAR_GAP seconds apart (default 180), every poll between them
# clear too. Clear means both:
#   - no ncpfold.score process of this user exists (pgrep -f on the command line: Paper A's scorings, GPU or CPU,
#     including the CPU phase before one reaches the card);
#   - no python compute process of any size is on the card (nvidia-smi's process name, or ps's, containing "python").
# A busy poll starts the count again. If pgrep or nvidia-smi fails, the poll counts as busy. release removes the flag
# only when it holds this job's TAG. No new job starts once late() is true: the flag is then released.
#
# Needs from the caller: FLAG, TAG, say (log one line), late (0 once no new job may start).
# Optional: CARD_POLL (seconds between polls, default 60), CLEAR_GAP (default 180).
CARD_POLL="${CARD_POLL:-60}"; CLEAR_GAP="${CLEAR_GAP:-180}"

ours() { [ -f "$FLAG" ] && [ "$(cat "$FLAG" 2>/dev/null)" = "$TAG" ]; }
release() { if ours; then rm -f "$FLAG"; say "flag removed"; fi; }

card_busy() {  # 0 (busy) with the reason on stdout; 1 when the card is clear
    local pids rc apps pid name n=0
    pids=$(pgrep -u "$(id -u)" -f 'ncpfold[.]score'); rc=$?
    [ $rc -eq 0 ] && { echo "ncpfold.score running ($(echo "$pids" | wc -l) process(es))"; return 0; }
    [ $rc -eq 1 ] || { echo "pgrep failed (rc=$rc)"; return 0; }
    apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null) \
        || { echo "nvidia-smi failed"; return 0; }
    while IFS=, read -r pid name; do
        pid=$(echo "$pid" | tr -dc 0-9); [ -n "$pid" ] || continue
        echo "$name $(ps -o comm= -p "$pid" 2>/dev/null)" | grep -qi python && n=$((n + 1))
    done <<< "$apps"
    [ $n -gt 0 ] && { echo "$n python process(es) on the card"; return 0; }
    return 1
}

take_card() {  # 0 with the flag ours and the card clear; 1 once late
    local said=0 t0 w h=0 why last="" first="" now polls=0
    until ( set -C; echo "$TAG" > "$FLAG" ) 2>/dev/null; do
        late && return 1
        [ $said = 0 ] && { say "the card flag is held by another job ($(cut -d' ' -f1-3 "$FLAG" 2>/dev/null)); waiting for it"; said=1; }
        sleep "$CARD_POLL"
    done
    say "flag set ($TAG): Paper A's runners start nothing new; waiting for no ncpfold.score and no python on the card" \
        "at two polls ${CLEAR_GAP}s apart"
    t0=$(date +%s)
    while :; do
        polls=$((polls + 1))
        if why=$(card_busy); then
            if [ -n "$first" ]; then say "card busy again: $why; the count starts again"
            elif [ "$why" != "$last" ]; then say "waiting: $why (never starts beside it)"; fi
            last=$why; first=""
            w=$(( $(date +%s) - t0 ))
            [ $(( w / 3600 )) -gt $h ] && { h=$(( w / 3600 )); say "still waiting after $h h: $why"; }
        else
            last=""; now=$(date +%s)
            if [ -z "$first" ]; then first=$now
            elif [ $(( now - first )) -ge "$CLEAR_GAP" ]; then
                say "card clear: no ncpfold.score and no python on the card at polls $(( now - first ))s apart ($polls polls)"
                return 0
            fi
        fi
        late && { release; return 1; }
        sleep "$CARD_POLL"
    done
}
