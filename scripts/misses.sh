#!/usr/bin/env bash
# Cache misses on returning turns, by the tool pause before the turn (report, Table 1).
# A miss: the turn recomputed at least 256 tokens of its previous prompt (block-aligned).
# Only requests that arrived in the measurement window count. Needs jq.
#
# Usage: scripts/misses.sh <runs dir> <name> [policies...]
#   scripts/misses.sh results/replay a100-14b-nocpu lru continuum remaining remaining+continuum oracle
# Prints one row per (policy, pool/seed): turns, misses, misses after <5 s / 5-30 s / >=30 s pauses,
# turns in each pause class, mean TTFT of missed turns (ms), mean time per output token (ms).
set -euo pipefail
root=$1; name=$2; shift 2
printf 'policy\tcell\tturns\tmisses\tm<5\tm5-30\tm>=30\tn<5\tn5-30\tn>=30\tmiss_ttft_ms\ttpot_ms\n'
for p in "$@"; do
  for run in "$root/$name-$p"/load*/*/seed*; do
    lo=$(jq .warmup_s "$run/config.json"); hi=$(jq '.warmup_s + .duration_s' "$run/config.json")
    jq -s -r --arg p "$p" --arg c "${run#"$root/$name-$p/"}" --argjson lo "$lo" --argjson hi "$hi" '
      (map(select(.ttft != null)) | sort_by(.sid, .turn)) as $r
      | [range(1; $r | length) as $i
         | select($r[$i].sid == $r[$i-1].sid and $r[$i].turn == $r[$i-1].turn + 1
                  and $r[$i].arrival >= $lo and $r[$i].arrival < $hi)
         | {pause: $r[$i].pause_before_s, ttft: $r[$i].ttft,
            lost: ((($r[$i-1].served_prompt_tokens / 16 | floor) * 16) - $r[$i].cached_tokens)}] as $t
      | ($t | map(select(.lost >= 256))) as $m
      | def n(xs; a; b): xs | map(select(.pause >= a and .pause < b)) | length;
        [$p, $c, ($t | length), ($m | length),
         n($m; 0; 5), n($m; 5; 30), n($m; 30; 1e9), n($t; 0; 5), n($t; 5; 30), n($t; 30; 1e9),
         ($m | map(.ttft) | if length > 0 then add / length * 1000 | round else 0 end),
         ([$r[] | select(.arrival >= $lo and .arrival < $hi and .output_tokens > 1)
           | (.finish - .first_token) / (.output_tokens - 1)] | add / length * 1e5 | round / 100)]
      | @tsv' "$run/requests.jsonl"
  done
done
