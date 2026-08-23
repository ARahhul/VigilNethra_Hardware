#!/bin/bash
set -e
rm -f ~/memlog.txt
(
  while true; do
    ts=$(date +%T)
    mem=$(free -m | awk '/Mem:/{printf "used=%s free=%s avail=%s", $3, $4, $7}')
    swap=$(free -m | awk '/Swap:/{printf "swapused=%s", $3}')
    echo "$ts $mem $swap" >> ~/memlog.txt
    sleep 1
  done
) &
SAMPLER_PID=$!

echo "START $(date +%T)"
python3 ~/dual_capture_test.py "$1" "$2" "$3"
echo "END $(date +%T)"

kill $SAMPLER_PID 2>/dev/null || true
