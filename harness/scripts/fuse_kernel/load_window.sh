#!/bin/bash
# load_window.sh CLIENT [SECONDS] [CONC] [PROMPTS] [OPEN_AFTER] [RANKS]: serve_trace.sh's --between on a server started with
# the profiler: the daily's load at CONC (8K in, 1K out, PROMPTS requests, default max(10 x CONC, 100)), and a
# torch-profiler window of SECONDS (4) once the load has served OPEN_AFTER seconds (45), so that the window holds serving's
# own mix at that level: decode steps and the steps that carry the prefills between them. A load's requests run in
# waves (equal lengths, the synthetic acceptance): a window shorter than a wave can hold decode steps only (MiniMax-M3.1
# at c48, 4 s, 12-14), and a load shorter than OPEN_AFTER + SECONDS ends before the window closes (c8's 80 requests run
# about 40 s). The client is stopped once the window's traces are written: RANKS of them (the server's ranks, one
# file each; unset, the ones there when two looks 2 s apart agree). Out: $FK_OUT/prof/a0/*.trace.json.gz (every
# rank), $FK_OUT/a0_load.{json,log}; exit 1 where the load ended before the window or no trace came.
set -uo pipefail
CL=$1
HOLD=${2:-4}
CONC=${3:-48}
PROMPTS=${4:-$((10 * CONC > 100 ? 10 * CONC : 100))}
OPEN=${5:-45}
RANKS=${6:-}
before=$(find "$FK_OUT/prof" -maxdepth 1 -name '*.gz' 2> /dev/null | sort)
(cd "$CL" && PYTHONPATH=$CL python3 -m infx.bench_serving.benchmark_serving --backend vllm \
  --base-url "http://127.0.0.1:$FK_PORT" --model "$FK_SERVED" --tokenizer "$FK_MODEL" --trust-remote-code \
  --dataset-name random --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1.0 \
  --seed 4848 --num-prompts "$PROMPTS" --max-concurrency "$CONC" --request-rate inf --ignore-eos --num-warmups 0 \
  --percentile-metrics ttft,tpot,itl,e2el --save-result --result-dir "$FK_OUT" --result-filename a0_load.json) \
  > "$FK_OUT/a0_load.log" 2>&1 &
CP=$!
metric() { curl -s -m 2 "http://127.0.0.1:$FK_PORT/metrics" | awk -v k="^vllm:$1" '$0 ~ k {s += $2} END {print int(s)}'; }
# OPEN_AFTER counts from the load's first request served, not from the client's start: the client draws and tokenizes
# its prompts first (c8's 160 prompts of 8K: past 15 s), and a window opened before that holds the ramp, not the load
for _ in $(seq 240); do
  [ "$(metric num_requests_running)" -gt 0 ] && break
  kill -0 $CP 2> /dev/null || break
  sleep 1
done
sleep "$OPEN"
kill -0 $CP 2> /dev/null || { echo "a0: the load ended before the window opened"; exit 1; }
echo "a0: window of $HOLD s at c$CONC opens with $(metric num_requests_running) running, $(metric num_requests_waiting) waiting"
curl -s -m 60 -X POST "http://127.0.0.1:$FK_PORT/start_profile" > /dev/null
sleep "$HOLD"
curl -s -m 600 -X POST "http://127.0.0.1:$FK_PORT/stop_profile" > /dev/null
kill -0 $CP 2> /dev/null || echo "a0: (!) the load ended inside the window: its last seconds held no load"
mkdir -p "$FK_OUT/prof/a0"
ok=
for _ in $(seq 300); do # every rank's file, whole (gzip reads it to its end)
  new=$(comm -13 <(echo "$before") <(find "$FK_OUT/prof" -maxdepth 1 -name '*.gz' 2> /dev/null | sort))
  n=$(echo "$new" | grep -c .)
  if [ "$n" -ge "${RANKS:-1}" ] && { [ -n "$RANKS" ] || [ "$n" = "${seen:-}" ]; } && echo "$new" | xargs -n 1 gzip -t 2> /dev/null; then
    ok=1
    break
  fi
  seen=$n
  sleep 2
done
for f in $(comm -13 <(echo "$before") <(find "$FK_OUT/prof" -maxdepth 1 -name '*.gz' 2> /dev/null | sort)); do
  mv "$f" "$FK_OUT/prof/a0/"
done
kill $CP 2> /dev/null
wait $CP 2> /dev/null
echo "a0: $(find "$FK_OUT/prof/a0" -mindepth 1 -maxdepth 1 | wc -l) trace(s), $(du -sh "$FK_OUT/prof/a0" | cut -f1)$([ -n "$ok" ] || echo ' (!) not every rank whole after 600 s')"
[ -n "$ok" ]
