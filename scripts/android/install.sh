#!/usr/bin/env bash
# Sideload the UFH intranet APK via adb (USB or --host ip:port over LAN/Tailscale).
set -euo pipefail
APK="clients/android/ufh-intranet/app/build/outputs/apk/debug/app-debug.apk"
HOST=""; DRY=0
usage() { echo "Usage: $0 [--apk PATH] [--host IP[:PORT]] [--dry-run]"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --apk) APK="${2:?--apk needs a path}"; shift 2 ;;
    --host) HOST="${2:?--host needs ip[:port]}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown arg $1" >&2; usage >&2; exit 2 ;;
  esac
done
if [ -n "$HOST" ]; then
  IP="${HOST%%:*}"
  if ! [[ "$IP" =~ ^([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})$ ]]; then
    echo "error: --host must be an IPv4 address (got '$IP')" >&2; exit 2; fi
  a=${BASH_REMATCH[1]}; b=${BASH_REMATCH[2]}
  if ! { [ "$a" -eq 10 ] || { [ "$a" -eq 172 ] && [ "$b" -ge 16 ] && [ "$b" -le 31 ]; } \
        || { [ "$a" -eq 192 ] && [ "$b" -eq 168 ]; } || { [ "$a" -eq 100 ] && [ "$b" -ge 64 ] && [ "$b" -le 127 ]; }; }; then
    echo "error: refusing non-LAN host '$IP' (allowed: 10/8, 172.16/12, 192.168/16, 100.64/10)" >&2; exit 2; fi
  case "$HOST" in *:*) ;; *) HOST="$HOST:5555" ;; esac
fi
if [ "$DRY" -eq 1 ]; then
  [ -n "$HOST" ] && echo "[dry-run] adb connect $HOST"
  echo "[dry-run] adb install -r $APK"; exit 0
fi
command -v adb >/dev/null || { echo "error: adb not found. Install Android SDK platform-tools." >&2; exit 1; }
[ -f "$APK" ] || { echo "error: APK not found: $APK (build: cd clients/android/ufh-intranet && ./gradlew assembleDebug)" >&2; exit 1; }
[ -n "$HOST" ] && adb connect "$HOST"
adb install -r "$APK"
