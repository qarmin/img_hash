#!/usr/bin/env bash
# usage: timed.sh <recipe-name> <command...>; appends date, recipe, seconds and exit code to tmp/logs/timings.tsv
name="$1"
shift
start=$(date +%s)
"$@"
code=$?
mkdir -p tmp/logs
printf '%s\t%s\t%s\t%s\n' "$(date +%F_%T)" "$name" "$(( $(date +%s) - start ))" "$code" >> tmp/logs/timings.tsv
exit "$code"
