#!/bin/bash
# Kill Ollama's model runner before memory or load gets near the watchdog's reboot threshold (load 200).
MIN_AVAIL_GB=${MIN_AVAIL_GB:-10}; MAX_LOAD=${MAX_LOAD:-60}
LOG=~/.local/ollama/probe/guard.log
echo "$(date +%T) guard start: min_avail=${MIN_AVAIL_GB}G max_load=${MAX_LOAD}" >> $LOG
n=0
while true; do
  avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo); avail_gb=$((avail_kb/1048576))
  load=$(cut -d' ' -f1 /proc/loadavg); load_i=${load%.*}
  if [ "$avail_gb" -lt "$MIN_AVAIL_GB" ] || [ "$load_i" -ge "$MAX_LOAD" ]; then
    echo "$(date +%T) TRIP avail=${avail_gb}G load=$load -> killing llama-server" >> $LOG
    pkill -9 -x llama-server
    sleep 5
  fi
  n=$((n+1)); [ $((n % 15)) -eq 0 ] && echo "$(date +%T) ok avail=${avail_gb}G load=$load" >> $LOG
  sleep 1
done
