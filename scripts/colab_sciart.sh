#!/usr/bin/env bash
# Local helper for the headless SciArt job (official Colab CLI).
#
#   ./scripts/colab_sciart.sh start L4
#   ./scripts/colab_sciart.sh a100          # retry A100, fall back to L4
#   ./scripts/colab_sciart.sh status
#   ./scripts/colab_sciart.sh resume L4
#   ./scripts/colab_sciart.sh stop
#
# The job itself lives on the VM; this script only allocates a session, mounts
# Drive and launches scripts/sciart_bootstrap.py.  Killing this script or losing
# the local connection does not stop the remote kernel.
set -euo pipefail

SESSION="${SCIART_SESSION:-sciart}"
DRIVE_HOME="${SCIART_DRIVE_HOME:-/content/drive/MyDrive/Magister/Thesis/Script}"
JOB_DIR="${DRIVE_HOME%/}/sciart/job"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BOOTSTRAP="${REPO_ROOT}/scripts/sciart_bootstrap.py"
PHASE="${SCIART_PHASE:-tier0}"
# Use the branch you are actually on unless explicitly overridden.  This keeps
# `start` working before the headless branch is merged.
SCIART_BRANCH="${SCIART_BRANCH:-$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || true)}"
STATUS_LOCAL="${TMPDIR:-/tmp}/sciart_status.md"

die() { echo "error: $*" >&2; exit 1; }

need_colab() {
  command -v colab >/dev/null 2>&1 || \
    die "colab CLI not found. Install with: uv tool install google-colab-cli"
}

session_exists() {
  colab sessions 2>/dev/null | grep -q "${SESSION}"
}

ensure_session() {
  local gpu="$1"
  if session_exists; then
    echo "using existing session: ${SESSION}"
  else
    echo "allocating ${SESSION} (${gpu}) ..."
    colab new -s "${SESSION}" --gpu "${gpu}"
  fi
  colab drivemount -s "${SESSION}"
}

launch() {
  local extra=(--env "SCIART_DRIVE_HOME=${DRIVE_HOME}")
  if [[ -n "${PHASE}" ]]; then
    extra+=(--env "SCIART_PHASE=${PHASE}")
  fi
  if [[ "${SCIART_FORCE:-0}" == "1" ]]; then
    extra+=(--env "SCIART_FORCE=1")
  fi
  if [[ -n "${SCIART_BRANCH:-}" ]]; then
    extra+=(--env "SCIART_BRANCH=${SCIART_BRANCH}")
  fi
  if [[ -n "${SCIART_DATASET_SOURCE:-}" ]]; then
    extra+=(--env "SCIART_DATASET_SOURCE=${SCIART_DATASET_SOURCE}")
  fi
  if [[ "${SCIART_FORCE_DATASET:-0}" == "1" ]]; then
    extra+=(--env "SCIART_FORCE_DATASET=1")
  fi
  if [[ "${SCIART_WITH_IMAGES:-0}" == "1" ]]; then
    extra+=(--env "SCIART_WITH_IMAGES=1")
  fi
  echo "launching ${BOOTSTRAP} on ${SESSION} (phase=${PHASE}) ..."
  colab exec -s "${SESSION}" --timeout 0 "${extra[@]}" -f "${BOOTSTRAP}"
}

cmd_start() {
  need_colab
  ensure_session "${1:-${SCIART_GPU:-L4}}"
  launch
}

cmd_a100() {
  need_colab
  local gpu="A100"
  if session_exists; then
    echo "using existing session: ${SESSION}"
    colab drivemount -s "${SESSION}"
    launch
    return
  fi
  local i
  for i in 1 2 3 4; do
    echo "attempt ${i}: allocating ${SESSION} (${gpu}) ..."
    if colab new -s "${SESSION}" --gpu "${gpu}"; then
      colab drivemount -s "${SESSION}"
      launch
      return
    fi
    echo "A100 unavailable; sleeping $((i * 45))s"
    sleep $((i * 45))
  done
  echo "A100 still unavailable; falling back to L4"
  cmd_start L4
}

cmd_resume() {
  need_colab
  # The previous VM may still be alive. Stop it first so two runners cannot
  # write the same state; the ledger on Drive makes this safe.
  if session_exists; then
    echo "stopping old session ${SESSION} ..."
    colab stop -s "${SESSION}" || true
  fi
  SCIART_FORCE=1 cmd_start "${1:-${SCIART_GPU:-L4}}"
}

cmd_status() {
  need_colab
  if ! session_exists; then
    echo "no active session ${SESSION}; showing last downloaded status if any"
  fi
  if colab download -s "${SESSION}" "${JOB_DIR}/status.md" "${STATUS_LOCAL}" 2>/dev/null; then
    cat "${STATUS_LOCAL}"
  else
    echo "could not download ${JOB_DIR}/status.md"
    echo "try: colab sessions; colab status -s ${SESSION}"
    exit 1
  fi
}

cmd_tail() {
  need_colab
  local unit="${1:-}"
  [[ -n "${unit}" ]] || die "usage: $0 tail <unit>"
  local remote="${JOB_DIR}/logs/${unit}.log"
  local local_log="${TMPDIR:-/tmp}/sciart_${unit}.log"
  colab download -s "${SESSION}" "${remote}" "${local_log}"
  tail -n 80 "${local_log}"
}

cmd_head() {
  need_colab
  local unit="${1:-}"
  [[ -n "${unit}" ]] || die "usage: $0 head <unit>"
  local remote="${JOB_DIR}/logs/${unit}.log"
  local local_log="${TMPDIR:-/tmp}/sciart_${unit}.log"
  colab download -s "${SESSION}" "${remote}" "${local_log}"
  head -n 60 "${local_log}"
}

cmd_local_tail() {
  need_colab
  local unit="${1:-}"
  [[ -n "${unit}" ]] || die "usage: $0 local-tail <unit>"
  local remote="/content/sciart/job/logs/${unit}.log"
  local local_log="${TMPDIR:-/tmp}/sciart_${unit}.live.log"
  colab download -s "${SESSION}" "${remote}" "${local_log}"
  tail -n 80 "${local_log}"
}

cmd_local_head() {
  need_colab
  local unit="${1:-}"
  [[ -n "${unit}" ]] || die "usage: $0 local-head <unit>"
  local remote="/content/sciart/job/logs/${unit}.log"
  local local_log="${TMPDIR:-/tmp}/sciart_${unit}.live.log"
  colab download -s "${SESSION}" "${remote}" "${local_log}"
  head -n 60 "${local_log}"
}

cmd_logs() {
  need_colab
  echo "== VM local logs (/content/sciart/job/logs) =="
  colab ls -s "${SESSION}" /content/sciart/job/logs || true
  echo
  echo "== Drive logs (${JOB_DIR}/logs) =="
  colab ls -s "${SESSION}" "${JOB_DIR}/logs" || true
}

cmd_stop() {
  need_colab
  colab stop -s "${SESSION}"
}

cmd_sessions() { need_colab; colab sessions; }
cmd_url() { need_colab; colab url -s "${SESSION}" --open; }

usage() {
  cat <<EOF
usage: $0 <command> [args]

commands:
  start [L4|A100]   allocate (or reuse) a session, mount Drive, launch job
  a100              retry A100 allocation, fall back to L4
  resume [L4|A100]  stop the old session, then start with --force
  status            download and print the Drive status dashboard
  tail <unit>       download and tail one unit log (e.g. select:semantic)
  head <unit>       download and show the start of a completed unit log
  local-head <unit>  show the VM-local log while the unit is still running
  local-tail <unit>  tail the VM-local log while the unit is still running
  logs              list VM-local and Drive unit logs
  sessions          list active Colab sessions
  url               open the session in a browser
  stop              stop the named session

environment:
  SCIART_SESSION     default: sciart
  SCIART_DRIVE_HOME  default: /content/drive/MyDrive/Magister/Thesis/Script
  SCIART_PHASE       default: tier0 (smoke|tier0|tier1|full|selection|recovery)
  SCIART_BRANCH      default: current git branch
  SCIART_DATASET_SOURCE  prepared dataset dir or zip override
  SCIART_FORCE_DATASET=1 re-extract the local dataset
  SCIART_WITH_IMAGES=1 restore dataset/images for eval/metrics
  SCIART_GPU         default: L4
EOF
}

case "${1:-}" in
  start)    shift; cmd_start "${1:-}" ;;
  a100)     cmd_a100 ;;
  resume)   shift; cmd_resume "${1:-}" ;;
  status)   cmd_status ;;
  tail)     shift; cmd_tail "${1:-}" ;;
  head)     shift; cmd_head "${1:-}" ;;
  local-head) shift; cmd_local_head "${1:-}" ;;
  local-tail) shift; cmd_local_tail "${1:-}" ;;
  logs)     cmd_logs ;;
  sessions) cmd_sessions ;;
  url)      cmd_url ;;
  stop)     cmd_stop ;;
  *)        usage; exit 2 ;;
esac
