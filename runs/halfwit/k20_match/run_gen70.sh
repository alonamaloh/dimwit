#!/bin/bash
# K=20 match gen 70 vs gen 0 (user, 2026-12-13), same settings as gen 30 vs gen 0.
# Waits for the Halfwit ladder (STOP set) to exit after gen 71, then plays 100 pairs.
cd /home/alvaro/claude/go
while kill -0 1447654 2>/dev/null; do sleep 30; done
echo "ladder exited $(date)" >> runs/halfwit/k20_match/gen70_vs_gen0.log
E="build-next/gtp --size 19 --komi 7.5 --win-weight 20 --policy-temperature 1.4 --uniform-prior 0.02 --human-scoring 1 --resign-below 0.005 --max-tree-gb 4 --clock-reserve 10 --quiet 1"
exec .venv/bin/python -u python/tools/gtp_match.py --a "$E --weights runs/halfwit/nets/net19_00070.bin --seed 71" --b "$E --weights deploy/cgos/net19_halfwit0_k20.bin --seed 72" --label "gen 70 vs gen 0, K=20, 30 s" --pairs 100 --size 19 --komi 7.5 --main-time 30 --time-grace 30 --human-scoring --seed 2070 --json runs/halfwit/k20_match/gen70_vs_gen0.jsonl >> runs/halfwit/k20_match/gen70_vs_gen0.log 2>&1
