#!/bin/bash
# wait-gpu.sh GIB SECONDS : wait for the previous model to leave the GPU.
# The driver frees GTT after the process exits, not when systemd returns.
# Never fails the start: the engine sizes itself to whatever is free.
for _ in $(seq "$2"); do
  used=$(cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | sort -n | tail -1)
  [ "${used:-0}" -lt $(($1 * 1073741824)) ] && exit 0
  sleep 1
done
echo "GPU memory still in use after $2 s; starting anyway"
