
#!/usr/bin/env bash
set -Eeuo pipefail

# Usage:
#   ./profile_mesa.sh <inference command> [args...]
#
# Required environment:
#   TRACEBOX=/path/to/tracebox
#   MESA_BUILD=/path/to/mesa/build
#
# Optional:
#   DURATION=60
#   OUTPUT=./inference.perfetto-trace
#   GPU_COUNTERS=1
#   GPU_STAGES=1

DURATION="${DURATION:-60}"
OUTPUT="${OUTPUT:-./inference.perfetto-trace}"
GPU_COUNTERS="${GPU_COUNTERS:-1}"
GPU_STAGES="${GPU_STAGES:-1}"

: "${TRACEBOX:?Set TRACEBOX to your tracebox binary}"
: "${MESA_BUILD:?Set MESA_BUILD to your Mesa build directory}"

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 <inference command> [args...]"
    exit 1
fi

TRACEBOX="$(realpath "$TRACEBOX")"
MESA_BUILD="$(realpath "$MESA_BUILD")"
OUTPUT="$(realpath -m "$OUTPUT")"

PPS="$MESA_BUILD/src/tool/pps/pps-producer"

[[ -x "$TRACEBOX" ]] || {
    echo "ERROR: tracebox not executable: $TRACEBOX"
    exit 1
}

if [[ "$GPU_COUNTERS" == 1 && ! -x "$PPS" ]]; then
    echo "ERROR: pps-producer not found: $PPS"
    exit 1
fi

mkdir -p "$(dirname "$OUTPUT")"

WORKDIR="$(mktemp -d)"
CONFIG="$WORKDIR/trace.cfg"

TRACE_PID=""
PPS_PID=""
APP_PID=""

cleanup() {
    local pid

    for pid in "$APP_PID" "$TRACE_PID" "$PPS_PID"; do
        if [[ -n "$pid" ]]; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done

    for pid in "$APP_PID" "$TRACE_PID" "$PPS_PID"; do
        if [[ -n "$pid" ]]; then
            wait "$pid" 2>/dev/null || true
        fi
    done

    rm -rf "$WORKDIR"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---------------------------------------
# Generate Perfetto configuration
# ---------------------------------------

cat > "$CONFIG" <<EOF
duration_ms: $((DURATION * 1000))

buffers {
    size_kb: 65536
    fill_policy: DISCARD
}

data_sources {
    config {
        name: "linux.ftrace"
        ftrace_config {
            ftrace_events: "sched/sched_switch"
            ftrace_events: "sched/sched_waking"
            ftrace_events: "power/cpu_frequency"
        }
    }
}

data_sources {
    config {
        name: "linux.process_stats"
        process_stats_config {
            scan_all_processes_on_start: true
        }
    }
}
EOF

if [[ "$GPU_COUNTERS" == 1 ]]; then
    cat >> "$CONFIG" <<'EOF'

data_sources {
    config {
        name: "gpu.counters.v3d"
    }
}
EOF
fi

if [[ "$GPU_STAGES" == 1 ]]; then
    cat >> "$CONFIG" <<'EOF'

data_sources {
    config {
        name: "gpu.renderstages.broadcom"
    }
}
EOF
fi

# ---------------------------------------
# Start Perfetto tracing
# ---------------------------------------

echo "[1/4] Starting Perfetto"

sudo -v

sudo "$TRACEBOX" \
    --system-sockets \
    --txt \
    -c "$CONFIG" \
    -o "$OUTPUT" &

TRACE_PID=$!

# Give tracing services time to initialize.
sleep 3

if ! kill -0 "$TRACE_PID" 2>/dev/null; then
    echo "ERROR: Perfetto exited during startup"
    exit 1
fi

# ---------------------------------------
# Start Mesa performance counters
# ---------------------------------------

if [[ "$GPU_COUNTERS" == 1 ]]; then
    echo "[2/4] Starting V3D GPU counter producer"

    sudo env \
      V3D_DS_COUNTER="cycle-count,CLE-bin-thread-active-cycles,CLE-render-thread-active-cycles,QPU-total-uniform-cache-hit" \
      "$PPS" &

    PPS_PID=$!
    sleep 2

    if ! kill -0 "$PPS_PID" 2>/dev/null; then
        echo "ERROR: Mesa counter producer exited"
        exit 1
    fi
else
    echo "[2/4] GPU counters disabled"
fi

# ---------------------------------------
# Run inference using instrumented Mesa
# ---------------------------------------

echo "[3/4] Running inference: $*"

export MESA_GPU_TRACES=perfetto

# Execute in the Mesa build environment to
# load the instrumented driver and libraries.
meson devenv -C "$MESA_BUILD" -- "$@" &

APP_PID=$!
APP_STATUS=0

wait "$APP_PID" || APP_STATUS=$?
APP_PID=""

# ---------------------------------------
# Finish tracing
# ---------------------------------------

echo "[4/4] Finalizing trace"

# Allow remaining trace data to be collected.
sleep 2

if [[ -n "$TRACE_PID" ]]; then
    kill -INT "$TRACE_PID" 2>/dev/null || true
    wait "$TRACE_PID" 2>/dev/null || true
    TRACE_PID=""
fi

echo
echo "Trace saved: $OUTPUT"
echo "Open: https://ui.perfetto.dev"
echo "Inference exit status: $APP_STATUS"

exit "$APP_STATUS"
