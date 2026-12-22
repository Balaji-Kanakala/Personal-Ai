#!/bin/sh
# Deploy the checked-out commit on the server this script runs on.
#
# Run by the "deploy" job, on the runner that lives on the server (tag: server).
# The runner has already checked out the commit, so no git login is needed here.
#
# Needs two CI/CD variables (GitLab > Settings > CI/CD > Variables):
#   DEPLOY_DIR          folder the app runs from, e.g. /srv/personal-ai
#   DEPLOY_RESTART_CMD  command that restarts the app,
#                       e.g. "sudo systemctl restart personal-ai"
# Optional:
#   DEPLOY_HEALTH_URL   address that must answer once the app is back up
#
# The app must be started with:  gunicorn app:app --workers 1
# (one worker only: the agent's Q-table lives in that process's memory).

set -eu

fail() {
    echo "deploy: $1" >&2
    exit 1
}

[ -n "${DEPLOY_DIR:-}" ] || fail "DEPLOY_DIR is not set. Add it in Settings > CI/CD > Variables."
[ -n "${DEPLOY_RESTART_CMD:-}" ] || fail "DEPLOY_RESTART_CMD is not set. Add it in Settings > CI/CD > Variables."
[ -d "$DEPLOY_DIR" ] || fail "DEPLOY_DIR ($DEPLOY_DIR) does not exist on this machine."
[ -w "$DEPLOY_DIR" ] || fail "The runner's user ($(id -un)) cannot write to $DEPLOY_DIR."

commit="${CI_COMMIT_SHA:-HEAD}"

echo "deploy: copying $(git rev-parse --short "$commit") into $DEPLOY_DIR"
# Only files that are in git are copied; the saved memory.json and the
# virtual environment in DEPLOY_DIR are left alone.
git archive "$commit" | tar -x -C "$DEPLOY_DIR"

python="$DEPLOY_DIR/.venv/bin/python"
if [ ! -x "$python" ] && [ ! -x "$DEPLOY_DIR/.venv/Scripts/python.exe" ]; then
    echo "deploy: creating the virtual environment"
    "${PYTHON:-python3}" -m venv "$DEPLOY_DIR/.venv"
fi
[ -x "$python" ] || python="$DEPLOY_DIR/.venv/Scripts/python.exe"

echo "deploy: installing requirements"
"$python" -m pip install --quiet --disable-pip-version-check -r "$DEPLOY_DIR/requirements.txt"

echo "deploy: restarting the app"
( cd "$DEPLOY_DIR" && sh -c "$DEPLOY_RESTART_CMD" ) || fail "The restart command failed."

if [ -n "${DEPLOY_HEALTH_URL:-}" ]; then
    echo "deploy: waiting for $DEPLOY_HEALTH_URL"
    "$python" - "$DEPLOY_HEALTH_URL" <<'PY' || fail "The app did not answer at $DEPLOY_HEALTH_URL after the restart."
import sys, time, urllib.request

last = "no attempt made"

for attempt in range(20):
    try:
        with urllib.request.urlopen(sys.argv[1], timeout=5) as response:
            if response.status == 200:
                print("deploy: the app answered (HTTP 200)")
                sys.exit(0)
    except Exception as error:
        last = error
    time.sleep(3)

print(f"deploy: last error: {last}", file=sys.stderr)
sys.exit(1)
PY
fi

echo "deploy: done"
