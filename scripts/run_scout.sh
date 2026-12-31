#!/usr/bin/env bash
# run_scout.sh — one stateless idea-scout tick for the chokepoint project.
#
# Runs `claude -p` with read-only tools plus Write, hands it scripts/scout_prompt.md, and lets
# it write at most one file into docs/ideas/inbox/. Nothing accumulates between ticks: each run
# is a fresh process with no memory, and docs/IDEAS.md is the only thing stopping it repeating
# itself.
#
# Dom activates this himself, with launchd — this script does not schedule anything:
#   launchctl bootstrap gui/$(id -u) \
#     /Volumes/DOMS_DRIVE/projects/AI_projects/CEO_farm/chokepoint/scripts/com.chokepoint.scout.plist
# Stop it with:
#   launchctl bootout gui/$(id -u)/com.chokepoint.scout
#
# Notes on the failure modes, not the happy path:
# - launchd does not fire while the Mac is asleep. Missed ticks are missed, not queued.
# - Every run draws on the same subscription quota as an interactive session. --max-budget-usd
#   is the only thing bounding that; do not raise it casually.
# - macOS has no `timeout(1)`, so a wedged run is bounded by the budget cap and nothing else.
# - The drive is FAT and reports every file as executable. The mode bit here means nothing; the
#   plist invokes this through `bash`, so it does not need one.
# - Inbox files are gitignored. A tick that produces nothing is the expected outcome.
# - The run's own output is appended to logs/scout.log between its `start` and `end` lines, so
#   the log is a transcript as well as a ledger. Grep for `^20` to see only the ledger.

set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
cd "${repo_root}"

# Quiet no-ops. Neither case is worth a log line every three hours. Written as `if` blocks on
# purpose: under `set -e`, a bare `[ -d x ] && exit 0` kills the script with status 1 when the
# test is false.
if ! command -v claude >/dev/null 2>&1; then
    exit 0
fi
if [ -d "${repo_root}/.git/rebase-merge" ] || [ -d "${repo_root}/.git/rebase-apply" ]; then
    exit 0
fi

log_file="${repo_root}/logs/scout.log"
mkdir -p "${repo_root}/logs" "${repo_root}/docs/ideas/inbox"

log() {
    printf '%s  %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" >>"${log_file}"
}

out_file="docs/ideas/inbox/$(date -u +%Y-%m-%dT%H%M%SZ).md"

# The scout is told its output path rather than deriving one, so the wrapper owns the filename
# and two runs can never collide on it.
prompt="$(cat "${script_dir}/scout_prompt.md")"
prompt="${prompt}

OUTPUT FILE: ${out_file}
Write that file and no other. If nothing survived the constraints, write nothing and say so."

log "start ${out_file}"

set +e
claude -p "${prompt}" \
    --add-dir "$(cd "${repo_root}/.." && pwd)" \
    --allowedTools "Read,Grep,Glob,WebSearch,WebFetch,Write" \
    --permission-mode dontAsk \
    --permission-prompts none \
    --max-budget-usd 2 \
    >>"${log_file}" 2>&1
exit_code=$?
set -e

if [ -f "${repo_root}/${out_file}" ]; then
    log "end exit=${exit_code} wrote=${out_file}"
else
    log "end exit=${exit_code} wrote=none"
fi

exit 0
