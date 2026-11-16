#!/usr/bin/env bash
# Run on your Mac. Manage the GCP VM and copy this folder to it.
#   ./vm.sh create     create the VM (on-demand, Ubuntu 24.04)
#   ./vm.sh push       copy run_chrf.py + the remote scripts to ~/chrf on the VM
#   ./vm.sh setup      install Python packages on the VM (venv)
#   ./vm.sh ssh        open a shell on the VM
#   ./vm.sh status     progress of the three CPU jobs
#   ./vm.sh stop       stop the VM (disk kept, small cost)  |  ./vm.sh delete  delete VM + disk
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/config.env"
G=(gcloud); [[ -n "$PROJECT" ]] && G+=(--project "$PROJECT")
ssh_vm () { "${G[@]}" compute ssh "$VM" --zone "$ZONE" --command "$1"; }

case "${1:-}" in
  create)
    "${G[@]}" compute instances create "$VM" --zone "$ZONE" --machine-type "$MACHINE" \
      --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
      --boot-disk-size "${DISK_GB}GB" --boot-disk-type pd-balanced ;;
  push)
    ssh_vm "mkdir -p ~/$REMOTE_DIR"
    "${G[@]}" compute scp --zone "$ZONE" "$HERE/run_chrf.py" "$HERE/remote_setup.sh" \
      "$HERE/launch_cpu.sh" "$HERE/status.sh" "$VM:~/$REMOTE_DIR/" ;;
  setup)  ssh_vm "bash ~/$REMOTE_DIR/remote_setup.sh" ;;
  ssh)    "${G[@]}" compute ssh "$VM" --zone "$ZONE" ;;
  status) ssh_vm "bash ~/$REMOTE_DIR/status.sh" ;;
  stop)   "${G[@]}" compute instances stop "$VM" --zone "$ZONE" ;;
  delete) "${G[@]}" compute instances delete "$VM" --zone "$ZONE" ;;
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
