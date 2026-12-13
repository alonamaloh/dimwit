# Halfwit: the dedicated 19x19 ladder

Started 2026-12-09 03:20 (the user's design, 2026-12-08). Generation 0 = the combined ladder's (runs/mixed) network
after its generation 123 (init_from_mixed_gen123.pt), exported as nets/net19_00000.bin with a win head (CGOS
halfwit-19-0). Seeded with runs/mixed's 19x19 games (runs/halfwit_seed19: links to runs/mixed/data19 and swings19,
row counts in metrics.jsonl, rows_total in latest.pt). Settings in run.sh: 1200 19x19 games per generation (remote
first, local 200-game chunks for the rest), no gates (every candidate kept), each generation's games between the
newest and the previous network (selfplay --weights-b; local only until the workers are rebuilt), checkpoints/ per
generation. Work server and token shared with runs/mixed (work -> ../mixed/work).

Context at the switch: the combined ladder's gen-122 checks: 13x13 +0.65 +/- 0.32 vs gen 112; 19x19 -0.04 +/- 2.15
vs gen 112 (after +8.80 and +7.89 in the two checks before).

- 03:20 Loaded 593,665 seed rows from 8 generations (window 523,738). net19_00000.bin exported; work task
  posted for generation 0. Gen 0: 400 remote games ready (the combined ladder's last task), playing chunks here.
- 03:30 deploy/cgos/net19_halfwit0_k20.bin = nets/net19_00000.bin (K=20 checked), committed and pushed for the user's halfwit-19-0 bot.
- gen 0 net 1: , 19x19 1200 games, newest vs previous (no previous); mean +0.00 +/- 0.00 accepted, 49.1 min
- 04:10 Gen 1 failed at its start: build/selfplay lacked --weights-b (only build-next had it). Installed build-next/selfplay into build/ (old: build/selfplay.orig-weightsb) and restarted runs/halfwit/run.sh. checkpoints/gen_00000.pt was written.
- gen 1 net 2: , 19x19 1200 games, newest vs previous +1.06 +/- 1.53 (400 games); mean +1.06 +/- 1.53 accepted, 53.3 min
  (first newest-vs-previous measurement: gen 1 vs gen 0, from this machine's 400 games; remote games single-network)
- 06:17 USER: both play pages on halfwit-0: 19x19 runs/play/halfwit0/net19_halfwit0.bin (= runs/halfwit/nets/net19_00000.bin), 13x13 net13_halfwit0.bin (= runs/mixed/nets/net13_00124.bin, same weights); 9x9 unchanged (user's gen 108, John's gen 98). Games restored by the pages.
- gen 2 net 3: , 19x19 1200 games, newest vs previous +0.32 +/- 1.45 (400 games); mean +0.32 +/- 1.45 accepted, 52.3 min
- 06:28 9x9 for the pages: gen 108 (net9_00109) vs c0 (net9_c0_k20) +0.39 +/- 0.17 (801-799), 1600 games at check conditions: gen 108 stays.
- 06:38 9x9: gen 108 vs net9_00000 (the combined ladder's gen-0 export) +0.20 +/- 0.18 (793-806-1). With c0 (+0.39 +/- 0.17): gen 108 is at least as good at 9x9 as the start; keep it.
- 06:56 9x9 (user's question): halfwit-0 (runs/play/halfwit0/net9_halfwit0.bin) vs gen 108 (net9_00109): -0.32 +/- 0.20 (775-824-1), 1600 games. Halfwit-0 slightly weaker at 9x9 after 15 generations without 9x9 training; gen 108 stays for 9x9.
- gen 3 net 4: , 19x19 1200 games, newest vs previous -2.91 +/- 1.48 (400 games); mean -2.91 +/- 1.48 accepted, 69.1 min
  (69.1 min: the 9x9 matches shared the GPU; running sum of newest-vs-previous since gen 1: -1.5 +/- 2.6)
- gen 4 net 5: , 19x19 1400 games, newest vs previous +0.20 +/- 1.11 (600 games); mean +0.20 +/- 1.11 accepted, 76.1 min
  (76.1 min with one worker; running sum since gen 1: -1.3 +/- 2.8)
- 08:35 Progress page: Halfwit section added (https://claude.ai/artifact/2GmwbZTkLxLZLxyhm8K3op; collection data/mixed/halfwit, docs hNNNNN from runs/halfwit/page_rows.py; calc halfwit_chain; charts c_hw_chain, c_hw_vs; table t_halfwit). Rows for gens 0-4 written. Update it each generation.
- 08:37 USER wants a separate page: Halfwit Ladder, https://claude.ai/artifact/8uEcAi7ZAcJHbMYFEH9J8L (Data type; dataset 'halfwit' = saved rows data/halfwit/generations, docs hNNNNN from runs/halfwit/page_rows.py; calcs halfwit_chain, halfwit_games). Removed the short-lived Halfwit section from the combined page (back to its previous text).
- 10:01 USER: 10-generation check as self-play games that train (--check-games 400; commit 976314a). STOP set; restart.sh restarts after gen 5.
- gen 5 net 6: , 19x19 1200 games, newest vs previous +0.78 +/- 0.98 (800 games); mean +0.78 +/- 0.98 accepted, 100.5 min
  (100.5 min: one worker, 800 local games; running sum since gen 1: -0.5 +/- 2.9)
- gen 6 net 7: 19x19 1200 games, newest vs previous +0.73 +/- 1.01 (800 games); mean +0.73 +/- 1.01 accepted, 100.6 min
  (running sum since gen 1: +0.3 +/- 3.1)
- gen 7 net 8: 19x19 1200 games, newest vs previous -1.42 +/- 1.37 (400 games); mean -1.42 +/- 1.37 accepted, 53.9 min
  (400 local + 800 from firstpc; running sum since gen 1: -1.2 +/- 3.4)
- gen 8 net 9: 19x19 1200 games, newest vs previous +0.54 +/- 0.90 (800 games); mean +0.54 +/- 0.90 accepted, 101.8 min
  (running sum since gen 1: -0.7 +/- 3.5)
- gen 9 net 10: 19x19 1200 games, newest vs previous -0.14 +/- 1.00 (800 games); mean -0.14 +/- 1.00 accepted, 101.3 min
  (running sum since gen 1: -0.8 +/- 3.7)
- 16:53 gen 10 CHECK (self-play, 400 games, net19_00010 vs net19_00000): -6.54 +/- 1.89 — newest LOSES to generation 0 by 3.5 SE. Chain of newest-vs-previous through gen 9: -0.8 +/- 3.7 (consistent with a decline). Gen 10 had no newest-vs-previous games (firstpc's 800 covered the rest). Told the user; no rewind without their word.
- gen 10 net 11: 19x19 check vs generation 0: -6.54 +/- 1.89 (400 games), 19x19 1200 games, newest vs previous (no previous); mean +0.00 +/- 0.00 accepted, 54.9 min

## Rewind (2026-12-09 17:20, the user's word)
- First attempt kept as runs/halfwit_try1 (gens 0-10; check gen 10 vs 0: -6.54 +/- 1.89, 400 games). Stopped mid gen 11.
- Fresh runs/halfwit from the same generation 0 (init_from_mixed_gen123.pt, seed runs/halfwit_seed19) with one change:
  opening temperature 0.8 -> 0.3 and empty-board games 0.5 -> 0.25 (--temperature-moves 20 unchanged).
- Code (mixed_ladder): remote jobs from a later generation than the current one are dropped (old attempt's firstpc
  job, generation 11); served files are re-copied when their content changes (net19_00001.bin etc. reuse names).
- Cleared work/ready/selfplay19; renamed the old attempt's surprise-cache files to runs__halfwit_try1__*.
- Next check at generation 10 (vs generation 0).
- 17:50 USER suspects the training window (7-8 generations, ~530k rows). Evidence: the 0.5/0.8 openings ran in the
  combined ladder from its gen 95 while 19x19 still improved. Stopped the near-greedy run after 200 games of gen 0
  (kept as runs/halfwit_try2_aborted). USER chose "window only", "30 or 40 generations": restart from generation 0
  with the first attempt's openings (0.5 / 0.8) and a 2.9M-row window (~40 generations; all 2.4M existing 19x19 rows
  at the start). Check at generation 10 vs generation 0.
- 18:26 USER: generation 0's games don't depend on the window — reuse them. Stopped, copied runs/halfwit_try1/data19/gen_00000 (1200 games, same network; only the win-scale calibration differs, 5.517 vs 5.541), restarting.
- 18:30 USER: keep all of the first attempt's games. runs/halfwit_seed19b = links to runs/mixed/data19 gens 43-123 plus
  runs/halfwit_try1/data19 gens 1-10 as seed gens 124-133 (740,514 rows); metrics.jsonl and latest.pt (rows_total
  3,138,010) to match; run.sh --seed-run 19:runs/halfwit_seed19b:133. The 2.9M window now holds try1's games and
  drops the oldest combined-ladder generations.
- 18:55 firstpc's job taken 17:51 (during the near-greedy run: --empty-fraction 0.25 --opening-temperature 0.3, tagged generation 0) arrived 18:52; moved out of work/ready to runs/halfwit_try2_aborted/remote_jobs before the ladder used it. Current task: generation 1, first-attempt openings.
- (third start) gen 1 net 2: 19x19 1200 games, newest vs previous -0.14 +/- 0.96 (800 games); mean -0.14 +/- 0.96 accepted, 99.1 min
  (running sum since gen 1: -0.14 +/- 0.96)
- (third start) gen 2 net 3: 19x19 1200 games, newest vs previous +1.02 +/- 0.93 (800 games); mean +1.02 +/- 0.93 accepted, 100.4 min
  (running sum since gen 1: +0.88 +/- 1.33)
- (third start) gen 3 net 4: 19x19 1400 games, newest vs previous +0.71 +/- 1.11 (600 games); mean +0.71 +/- 1.11 accepted, 81.1 min
  (running sum since gen 1: +1.59 +/- 1.73)
- (third start) gen 4 net 5: 19x19 1200 games, newest vs previous +1.52 +/- 0.94 (800 games); mean +1.52 +/- 0.94 accepted, 100.6 min
  (running sum since gen 1: +3.11 +/- 1.97)
- (third start) gen 5 net 6: 19x19 1200 games, newest vs previous +1.14 +/- 0.96 (800 games); mean +1.14 +/- 0.96 accepted, 100.0 min
  (running sum since gen 1: +4.25 +/- 2.19)
- (third start) gen 6 net 7: 19x19 1200 games, newest vs previous +2.19 +/- 1.35 (400 games); mean +2.19 +/- 1.35 accepted, 52.1 min
  (running sum since gen 1: +6.45 +/- 2.57)
- (third start) gen 7 net 8: 19x19 1200 games, newest vs previous -0.14 +/- 0.97 (800 games); mean -0.14 +/- 0.97 accepted, 100.3 min
  (running sum since gen 1: +6.31 +/- 2.75)
- (third start) gen 8 net 9: 19x19 1200 games, newest vs previous -1.06 +/- 0.94 (800 games); mean -1.06 +/- 0.94 accepted, 99.2 min
  (running sum since gen 1: +5.25 +/- 2.91)
- (third start) gen 9 net 10: 19x19 1200 games, newest vs previous -2.37 +/- 1.23 (400 games); mean -2.37 +/- 1.23 accepted, 51.4 min
  (running sum since gen 1: +2.88 +/- 3.16)
- (third start) gen 10 net 11: 19x19 check vs generation 0: +4.69 +/- 1.54 (400 games), 19x19 1200 games, newest vs previous +0.41 +/- 1.45 (400 games); mean +0.41 +/- 1.45 accepted, 98.1 min
  (running sum since gen 1: +3.30 +/- 3.47) — 10-GENERATION CHECK vs generation 0: +4.69 +/- 1.54 (400 games), against the first attempt's -6.54 +/- 1.89 with the short window: the 40-generation window works (difference +11.2 +/- 2.4).
- (third start) gen 11 net 12: 19x19 1200 games, newest vs previous +0.70 +/- 0.92 (800 games); mean +0.70 +/- 0.92 accepted, 96.4 min
  (running sum since gen 1: +4.00 +/- 3.59)
- 11:24 USER: run the capturing-race input experiment. STOP set; runs/race_replay/run_all.sh pauses Halfwit after gen 12, replays (sanity: 1 gen without planes; then generations 0-10 with the race planes, python/tools/race_replay.py), evaluates on fixed sets (python/tools/race_eval.py; runs/race_replay/sets), then restarts Halfwit.
- (third start) gen 12 net 13: 19x19 1400 games, newest vs previous +0.52 +/- 1.06 (600 games); mean +0.52 +/- 1.06 accepted, 75.3 min
  (running sum since gen 1: +4.52 +/- 3.74)
- 13:48 Race-plane replay (grafted at zero, lr 0.002): no effect at gen 10 (race_own -0.0003 +/- 0.0002, cgos_own +0.019 +/- 0.014, general unchanged); the new stem weights reached only ~3% of the old ones' size. USER: train from scratch instead (Halfwit paused ~12-13 h), race counts only, 13x13 included, Manhattan -> path distance through empty points (race v2, also log1p/2 for the continuous plane). History: python/tools/build_history.py -> runs/history (combined ladder 13x13 gens 0-123 + 19x19 43-123, halfwit_try1 1-10, halfwit 0-13). Trainer python/tools/scratch_train.py (in order, window 2.9M per size, 4 samples/row, cosine 0.02->0.001, identical batches and shared initial weights for both networks). runs/scratch/run_all.sh: waits for Halfwit to stop after gen 13 (STOP set), trains race0 then race1, evaluates (race_eval sets), restarts Halfwit.
- (third start) gen 13 net 14: 19x19 1200 games, newest vs previous +2.44 +/- 1.33 (400 games); mean +2.44 +/- 1.33 accepted, 52.2 min
  (running sum since gen 1: +6.97 +/- 3.97) — then paused for the from-scratch race experiment.
- 14:31 Training started 14:19; the GPU filled up completely (a page starting a new engine would have failed), so restarted at 14:30 from step 10 with a 75% GPU-memory cap (commit above). Driver note: unattended upgrades replaced the NVIDIA 595.99 userland with 595.112 at 06:04 today; the kernel module is still 595.99 until a reboot, so nvidia-smi fails (NVML mismatch), but CUDA works (PyTorch and new contexts OK). Tell the user; a reboot fixes it — only when nothing is training.
- 14:53 MISTAKE: with the 75% cap both trainers ran out of GPU memory at once, and run_all.sh (no set -e) went on to restart Halfwit at 14:30 (gen 14 began). Stopped Halfwit at ~14:57 (gen 14's local games lost, STOP set again), halved the micro-batch (peak 5.6 GB), made run_all.sh stop on any failure, restarted it ~15:00; race0 resumes at step 10.
- 2026-12-11 00:54 From-scratch race experiment finished (race planes failed the rule: race_own -0.0012 +/- 0.0020, cgos_own +0.008 +/- 0.024, general KL +0.0065 +/- 0.0026 worse; Halfwit gen 13 far ahead of both from-scratch nets, general KL 0.490 vs 0.634). run_all.sh removed STOP and restarted Halfwit at gen 14.
- (third start) gen 14 net 15: 19x19 1200 games, all remote, no newest-vs-previous games; accepted, 5.5 min
- (third start) gen 15 net 16: 19x19 1200 games, all remote, no newest-vs-previous games; accepted, 5.4 min
- (third start) gen 16 net 17: 19x19 1200 games, all remote, no newest-vs-previous games; accepted, 5.4 min
  (running sum since gen 1: +6.97 +/- 3.97, unchanged: gens 14-16 have no measurement.) BACKLOG: the work server keeps workers busy past a task's target, so through the ~10 h pause firstpc kept playing gen-14 jobs (net19_00014) — about 4400 games. Gens 14, 15, 16 and most of 17 were trained on that backlog instead of the current net's games, with no local newest-vs-previous games. Kept (net 14 was the best net and its games are normal self-play); the gen-20 check vs gen 10 will show whether it cost anything. Next pause: also stop or retarget the remote self-play task.
- (third start) gen 17 net 18: 19x19 1200 games, newest vs previous -1.16 +/- 1.41 (400 games); mean -1.16 +/- 1.41 accepted, 50.9 min
  (running sum since gen 1, measured gens only: +5.81 +/- 4.21) — the last of the gen-14 backlog (800 games); fresh self-play from gen 18.
- (third start) gen 18 net 19: 19x19 1200 games, newest vs previous +0.07 +/- 1.02 (800 games); mean +0.07 +/- 1.02 accepted, 98.4 min
  (running sum since gen 1, measured gens only: +5.88 +/- 4.33) — first generation back on fresh self-play.
- (third start) gen 19 net 20: 19x19 1400 games, newest vs previous +1.67 +/- 1.23 (600 games); mean +1.67 +/- 1.23 accepted, 75.2 min
  (running sum since gen 1, measured gens only: +7.55 +/- 4.50)
- (third start) gen 20 net 21: 19x19 check vs generation 10: +3.33 +/- 1.59 (400 games), 19x19 1200 games, newest vs previous -0.10 +/- 1.43 (400 games); mean -0.10 +/- 1.43 accepted, 98.9 min
  (running sum since gen 1, measured gens only: +7.45 +/- 4.72) — 10-GENERATION CHECK vs generation 10: +3.33 +/- 1.59 (400 games). The measured newest-vs-previous gens 11-20 (all but 14-16) sum to +4.14 +/- 3.21, so the unmeasured backlog gens 14-16 contributed about -0.8 +/- 3.6: no sign the backlog cost anything. Gain per 10 gens: +4.69 (gens 1-10), +3.33 (gens 11-20); difference within noise.
- (third start) gen 21 net 22: 19x19 1200 games, newest vs previous +0.57 +/- 0.98 (800 games); mean +0.57 +/- 0.98 accepted, 96.9 min
  (running sum since gen 1, measured gens only: +8.02 +/- 4.82) Page: cumulative 10-generation-check charts added (points, and Elo from wins at komi 7.5 counting only games from the empty board or the 5 random moves, per the user: 320 of each check's 400 games). Check Elo: gen 10 vs 0 +72.7 +/- 19.8 (193/320), gen 20 vs 10 +28.3 +/- 19.5 (173/320); margins on the same games +5.14 +/- 1.58 and +4.22 +/- 1.44.
- (third start) gen 22 net 23: 19x19 1200 games, newest vs previous -3.15 +/- 1.37 (400 games); mean -3.15 +/- 1.37 accepted, 51.3 min
  (running sum since gen 1, measured gens only: +4.87 +/- 5.01) -2.3 SE, the largest drop of the third start so far; no gates, so kept. Watch gen 23; one of ~20 measured gens past 2 SE is about what chance gives.
- (third start) gen 23 net 24: 19x19 1200 games, newest vs previous +1.08 +/- 1.00 (800 games); mean +1.08 +/- 1.00 accepted, 97.8 min
  (running sum since gen 1, measured gens only: +5.95 +/- 5.11) No further drop after gen 22's -3.15.
- (third start) gen 24 net 25: 19x19 1200 games, newest vs previous +0.55 +/- 1.10 (800 games); mean +0.55 +/- 1.10 accepted, 96.7 min
  (running sum since gen 1, measured gens only: +6.50 +/- 5.23)
- (third start) gen 25 net 26: 19x19 1200 games, newest vs previous +2.21 +/- 1.42 (400 games); mean +2.21 +/- 1.42 accepted, 51.6 min
  (running sum since gen 1, measured gens only: +8.71 +/- 5.42)
- (third start) gen 26 net 27: 19x19 1200 games, newest vs previous +1.05 +/- 1.00 (800 games); mean +1.05 +/- 1.00 accepted, 97.8 min
  (running sum since gen 1, measured gens only: +9.76 +/- 5.51)
- (third start) gen 27 net 28: 19x19 1200 games, newest vs previous +0.74 +/- 0.99 (800 games); mean +0.74 +/- 0.99 accepted, 99.0 min
  (running sum since gen 1, measured gens only: +10.50 +/- 5.60) PLAN (the user, 2026-12-11): after gen 30, pause the ladder (STOP) and play a 200-game K=20 match, generation 30 (net19_00030) against generation 0 (deploy/cgos/net19_halfwit0_k20.bin, the CGOS bot), 30 s per side sudden death with a lenient referee (30 s grace; the user: measure the networks, not time management), CGOS engine settings (build-next/gtp, --win-weight 20, resignation as on CGOS, --clock-reserve 10), 100 random 5-move openings with colors swapped; firstpc keeps playing ladder games.
- (third start) gen 28 net 29: 19x19 1400 games, newest vs previous -1.41 +/- 1.26 (600 games); mean -1.41 +/- 1.26 accepted, 76.3 min
  (running sum since gen 1, measured gens only: +9.09 +/- 5.74)
- (third start) gen 29 net 30: 19x19 1200 games, newest vs previous -1.15 +/- 1.03 (800 games); mean -1.15 +/- 1.03 accepted, 98.0 min
  (running sum since gen 1, measured gens only: +7.94 +/- 5.83)
- (third start) gen 30 net 31: 19x19 check vs generation 20: +0.93 +/- 1.62 (400 games), 19x19 1200 games, newest vs previous -0.31 +/- 1.56 (400 games); mean -0.31 +/- 1.56 accepted, 97.3 min
  (running sum since gen 1, measured gens only: +7.63 +/- 6.03; checks: gen 10 vs 0 +4.69 +/- 1.54, gen 20 vs 10 +3.33 +/- 1.59, gen 30 vs 20 +0.93 +/- 1.62, sum +8.95 +/- 2.75)
- (third start) Paused after gen 30 (STOP) for the 200-game K=20 timed match, gen 30 vs gen 0.
- (third start) K=20 match, gen 30 (net19_00030.bin) vs gen 0 (deploy/cgos/net19_halfwit0_k20.bin), komi 7.5, 30 s sudden death + 30 s grace, play-page passing (--human-scoring), full GPU, 100 pairs: Elo -24 +/- 24, W-L 93-107 (gen 30 won 31 as Black, 62 as White), +0.38 +/- 1.61 points per game, mean 313 plies, no time losses, no games in overtime, no disputes, 126 min. Both nets carry the win head (scale 5.52 vs 5.71). Despite +8.95 +/- 2.75 points over gens 0-30 in the score-objective checks (komi 0), gen 30 is no better at winning at K=20 and komi 7.5. Log/json in runs/halfwit/k20_match/. Ladder resumed at gen 31.
- (third start) gen 31 net 32: 19x19 1200 games, newest vs previous (no previous); mean +0.00 +/- 0.00 accepted, 5.4 min (all 1200 games from firstpc's backlog during the match pause; no measurement)
  (running sum since gen 1, measured gens only: +7.63 +/- 6.03)
- (third start) gen 32 net 33: 19x19 1400 games, newest vs previous +1.82 +/- 1.31 (600 games); mean +1.82 +/- 1.31 accepted, 75.8 min
  (running sum since gen 1, measured gens only: +9.45 +/- 6.17)
- (third start) gen 33 net 34: 19x19 1200 games, newest vs previous -0.39 +/- 1.46 (400 games); mean -0.39 +/- 1.46 accepted, 52.5 min
  (running sum since gen 1, measured gens only: +9.06 +/- 6.34)
- (third start) gen 34 net 35: 19x19 1200 games, newest vs previous +0.17 +/- 1.38 (400 games); mean +0.17 +/- 1.38 accepted, 50.5 min
  (running sum since gen 1, measured gens only: +9.23 +/- 6.49)
- (third start) gen 35 net 36: 19x19 1200 games, newest vs previous +0.90 +/- 1.48 (400 games); mean +0.90 +/- 1.48 accepted, 51.0 min
  (running sum since gen 1, measured gens only: +10.13 +/- 6.66)
- (third start) Workers: alvaro-MS-7D37 is back since ~23:20 on 12-11 (idle since Dec 9); with firstpc, ~800 remote games/hour, so gens now have 800 remote (single-network) and only 400 measured games.
- (third start) gen 36 net 37: 19x19 1400 games, newest vs previous -1.43 +/- 1.07 (600 games); mean -1.43 +/- 1.07 accepted, 74.9 min
  (running sum since gen 1, measured gens only: +8.70 +/- 6.75)
- (third start) gen 37 net 38: 19x19 1200 games, newest vs previous +2.55 +/- 1.33 (400 games); mean +2.55 +/- 1.33 accepted, 50.8 min
  (running sum since gen 1, measured gens only: +11.25 +/- 6.88)
- (third start) gen 38 net 39: 19x19 1400 games, newest vs previous +0.27 +/- 1.15 (600 games); mean +0.27 +/- 1.15 accepted, 75.1 min
  (running sum since gen 1, measured gens only: +11.52 +/- 6.97)
- (third start) gen 39 net 40: 19x19 1200 games, newest vs previous -0.06 +/- 1.46 (400 games); mean -0.06 +/- 1.46 accepted, 51.1 min
  (running sum since gen 1, measured gens only: +11.46 +/- 7.12)
- (third start) gen 40 net 41: 19x19 check vs generation 30: +3.25 +/- 1.52 (400 games), 19x19 1400 games, newest vs previous -0.30 +/- 2.23 (200 games); mean -0.30 +/- 2.23 accepted, 75.6 min
  (running sum since gen 1, measured gens only: +11.16 +/- 7.46; checks: 10 vs 0 +4.69 +/- 1.54, 20 vs 10 +3.33 +/- 1.59, 30 vs 20 +0.93 +/- 1.62, 40 vs 30 +3.25 +/- 1.52, sum +12.20 +/- 3.14)
- (third start) gen 41 net 42: 19x19 1200 games, newest vs previous +1.82 +/- 1.44 (400 games); mean +1.82 +/- 1.44 accepted, 52.2 min
  (running sum since gen 1, measured gens only: +12.98 +/- 7.60)
- (third start) gen 42 net 43: 19x19 1400 games, newest vs previous -0.52 +/- 1.20 (600 games); mean -0.52 +/- 1.20 accepted, 74.7 min
  (running sum since gen 1, measured gens only: +12.46 +/- 7.69)
- (third start) gen 43 net 44: 19x19 1200 games, newest vs previous -0.18 +/- 1.47 (400 games); mean -0.18 +/- 1.47 accepted, 50.7 min
  (running sum since gen 1, measured gens only: +12.28 +/- 7.83)
- (third start) gen 44 net 45: 19x19 1400 games, newest vs previous +0.69 +/- 1.07 (600 games); mean +0.69 +/- 1.07 accepted, 75.0 min
  (running sum since gen 1, measured gens only: +12.97 +/- 7.90)
- (third start) gen 45 net 46: 19x19 1400 games, newest vs previous -0.10 +/- 1.08 (600 games); mean -0.10 +/- 1.08 accepted, 73.7 min
  (running sum since gen 1, measured gens only: +12.87 +/- 7.97)
- (third start) gen 46 net 47: 19x19 1200 games, newest vs previous -0.94 +/- 1.39 (400 games); mean -0.94 +/- 1.39 accepted, 50.5 min
  (running sum since gen 1, measured gens only: +11.93 +/- 8.09)
- (third start) gen 47 net 48: 19x19 1200 games, newest vs previous +1.52 +/- 1.34 (400 games); mean +1.52 +/- 1.34 accepted, 50.8 min
  (running sum since gen 1, measured gens only: +13.45 +/- 8.20)
- (third start) gen 48 net 49: 19x19 1200 games, newest vs previous +0.55 +/- 1.58 (400 games); mean +0.55 +/- 1.58 accepted, 50.8 min
  (running sum since gen 1, measured gens only: +14.00 +/- 8.35)
- (third start) gen 49 net 50: 19x19 1200 games, newest vs previous +2.12 +/- 1.42 (400 games); mean +2.12 +/- 1.42 accepted, 50.3 min
  (running sum since gen 1, measured gens only: +16.12 +/- 8.47)
- (third start) gen 50 net 51: 19x19 check vs generation 40: -1.58 +/- 1.64 (400 games), 19x19 1200 games, newest vs previous (no previous); mean +0.00 +/- 0.00 accepted, 51.9 min
  (unmeasured: all 400 local games were the check, the 800 remote games are single-network. Running sum since gen 1, measured gens only: +16.12 +/- 8.47; checks: 10 vs 0 +4.69 +/- 1.54, 20 vs 10 +3.33 +/- 1.59, 30 vs 20 +0.93 +/- 1.62, 40 vs 30 +3.25 +/- 1.52, 50 vs 40 -1.58 +/- 1.64, sum +10.62 +/- 3.54)
- (third start) gen 51 net 52: 19x19 1200 games, newest vs previous -0.32 +/- 1.34 (400 games); mean -0.32 +/- 1.34 accepted, 51.3 min
  (running sum since gen 1, measured gens only: +15.80 +/- 8.58)
- (third start) gen 52 net 53: 19x19 1400 games, newest vs previous +1.08 +/- 1.15 (600 games); mean +1.08 +/- 1.15 accepted, 74.9 min
  (running sum since gen 1, measured gens only: +16.88 +/- 8.66)
- (third start) gen 53 net 54: 19x19 1200 games, newest vs previous +0.74 +/- 1.49 (400 games); mean +0.74 +/- 1.49 accepted, 51.6 min
  (running sum since gen 1, measured gens only: +17.62 +/- 8.79)
- (third start) gen 54 net 55: 19x19 1400 games, newest vs previous +0.27 +/- 1.20 (600 games); mean +0.27 +/- 1.20 accepted, 73.4 min
  (running sum since gen 1, measured gens only: +17.89 +/- 8.87)
- (third start) gen 55 net 56: 19x19 1200 games, newest vs previous -1.77 +/- 1.42 (400 games); mean -1.77 +/- 1.42 accepted, 54.8 min
  (running sum since gen 1, measured gens only: +16.12 +/- 8.98)
- (third start) gen 56 net 57: 19x19 1200 games, newest vs previous +0.97 +/- 1.50 (400 games); mean +0.97 +/- 1.50 accepted, 50.6 min
  (running sum since gen 1, measured gens only: +17.09 +/- 9.10)
- (third start) gen 57 net 58: 19x19 1400 games, newest vs previous -0.78 +/- 1.18 (600 games); mean -0.78 +/- 1.18 accepted, 75.3 min
  (running sum since gen 1, measured gens only: +16.31 +/- 9.18)
- (third start) gen 58 net 59: 19x19 1200 games, newest vs previous -0.94 +/- 1.44 (400 games); mean -0.94 +/- 1.44 accepted, 50.7 min
  (running sum since gen 1, measured gens only: +15.37 +/- 9.29)
- (third start) gen 59 net 60: 19x19 1200 games, newest vs previous +1.18 +/- 1.37 (400 games); mean +1.18 +/- 1.37 accepted, 51.5 min
  (running sum since gen 1, measured gens only: +16.55 +/- 9.39)
- (third start) gen 60 net 61: 19x19 check vs generation 50: -1.66 +/- 1.49 (400 games), 19x19 1200 games, newest vs previous (no previous); mean +0.00 +/- 0.00 accepted, 51.5 min
  (unmeasured: all 400 local games were the check, the 800 remote games are single-network. Running sum since gen 1, measured gens only: +16.55 +/- 9.39; checks: 10 vs 0 +4.69 +/- 1.54, 20 vs 10 +3.33 +/- 1.59, 30 vs 20 +0.93 +/- 1.62, 40 vs 30 +3.25 +/- 1.52, 50 vs 40 -1.58 +/- 1.64, 60 vs 50 -1.66 +/- 1.49, sum +8.96 +/- 3.84)
- (third start) gen 61 net 62: 19x19 1200 games, newest vs previous +1.48 +/- 1.25 (400 games); mean +1.48 +/- 1.25 accepted, 51.0 min
  (running sum since gen 1, measured gens only: +18.03 +/- 9.47)
- (third start) gen 62 net 63: 19x19 1200 games, newest vs previous +0.04 +/- 1.64 (400 games); mean +0.04 +/- 1.64 accepted, 51.3 min
  (running sum since gen 1, measured gens only: +18.07 +/- 9.61)
- (third start) gen 63 net 64: 19x19 1200 games, newest vs previous +1.80 +/- 1.30 (400 games); mean +1.80 +/- 1.30 accepted, 51.5 min
  (running sum since gen 1, measured gens only: +19.87 +/- 9.70)
- (third start) gen 64 net 65: 19x19 1400 games, newest vs previous +0.15 +/- 1.15 (600 games); mean +0.15 +/- 1.15 accepted, 75.3 min
  (running sum since gen 1, measured gens only: +20.02 +/- 9.77)
- (third start) gen 65 net 66: 19x19 1400 games, newest vs previous +0.10 +/- 1.33 (600 games); mean +0.10 +/- 1.33 accepted, 74.5 min
  (running sum since gen 1, measured gens only: +20.12 +/- 9.86)
- (third start) gen 66 net 67: 19x19 1200 games, newest vs previous +0.23 +/- 1.59 (400 games); mean +0.23 +/- 1.59 accepted, 51.9 min
  (running sum since gen 1, measured gens only: +20.35 +/- 9.99)
- (third start) gen 67 net 68: 19x19 1200 games, newest vs previous -0.79 +/- 1.55 (400 games); mean -0.79 +/- 1.55 accepted, 51.3 min
  (running sum since gen 1, measured gens only: +19.56 +/- 10.11)
- (third start) gen 68 net 69: 19x19 1400 games, newest vs previous -1.58 +/- 1.25 (600 games); mean -1.58 +/- 1.25 accepted, 75.9 min
  (running sum since gen 1, measured gens only: +17.98 +/- 10.18)
- (third start) gen 69 net 70: 19x19 1200 games, newest vs previous -0.26 +/- 1.54 (400 games); mean -0.26 +/- 1.54 accepted, 50.1 min
  (running sum since gen 1, measured gens only: +17.72 +/- 10.30)
- (third start) gen 70 net 71: 19x19 check vs generation 60: -1.13 +/- 1.50 (400 games), 19x19 1200 games, newest vs previous (no previous); mean +0.00 +/- 0.00 accepted, 52.4 min
  (unmeasured: all 400 local games were the check, the 800 remote games are single-network. Running sum since gen 1, measured gens only: +17.72 +/- 10.30; checks: 10 vs 0 +4.69 +/- 1.54, 20 vs 10 +3.33 +/- 1.59, 30 vs 20 +0.93 +/- 1.62, 40 vs 30 +3.25 +/- 1.52, 50 vs 40 -1.58 +/- 1.64, 60 vs 50 -1.66 +/- 1.49, 70 vs 60 -1.13 +/- 1.50, sum +7.83 +/- 4.12)
- 14:01 USER: pause the ladder after gen 70 and play a match against generation 0 (wants to work on Tumbleweed). Gen 70 had already finished at 13:48 and gen 71 started; STOP set at 14:01, so the ladder stops after gen 71.
- (third start) gen 71 net 72: 19x19 1200 games, newest vs previous +1.42 +/- 1.61 (400 games); mean +1.42 +/- 1.61 accepted, 50.9 min
  (running sum since gen 1, measured gens only: +19.14 +/- 10.42)
- 14:39 Ladder stopped cleanly after gen 71 (STOP kept; restart only on the user's word). 14:39 K=20 match started (user's choice): gen 70 (net19_00070.bin) vs gen 0 (deploy/cgos/net19_halfwit0_k20.bin), 100 pairs, same settings as gen 30 vs gen 0 (k20_match/run_gen70.sh; log/json k20_match/gen70_vs_gen0.*).
- (third start) K=20 match, gen 70 (net19_00070.bin) vs gen 0 (deploy/cgos/net19_halfwit0_k20.bin), same settings as gen 30 vs gen 0 (komi 7.5, 30 s sudden death + 30 s grace, --human-scoring, CGOS engine flags), 100 pairs: Elo +31 +/- 24, W-L 109-91 (gen 70 won 40 as Black, 69 as White), +2.13 +/- 1.55 points per game, mean 316 plies, no time losses, no games in overtime, no disputes, 127 min. (Gen 30 vs gen 0 was Elo -24 +/- 24.) Ladder stays paused (STOP) until the user says otherwise.
