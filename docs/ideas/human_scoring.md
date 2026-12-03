# Idea: human-style passing and scoring for the play page (saved 2026-12-02, not implemented)

## Problem
The engine's search scores finished games by strict Tromp-Taylor (`Utility::terminal` uses `game.final_score()`:
every stone on the board counts as alive). So dimwit never passes while the opponent has dead stones on the board;
it captures them first. Humans pass earlier and expect dead stones to be removed.

The play page (`python/tools/play_server.py`) already scores differently: after two passes it asks the engine
`final_status_list dead` (from the network's ownership) and removes those stones before counting. The search does
not expect that removal, so the two disagree. Example: John Tromp's 9x9 win on 2026-12-02
(runs/play/games/20261202_175423_9x9.sgf). He passed with four of dimwit's dead stones on the board; dimwit passed
back, correctly under Tromp-Taylor (B+20); the page then removed its stones and scored B+30.

## Proposal
1. A gtp option (for example `--human-scoring`), used only by the play page:
   - The search scores finished games after removing chains whose ownership strongly favours the other side
     (a threshold such as |ownership| > 0.8 averaged over the chain; seki has ownership near 0, so it stays).
   - Dead-stone marking from the current move's root ownership (one estimate per move), not a network call at
     every terminal leaf: passes only happen at the end, so it is close enough and cheap.
   - Prefer passing on exact ties (capturing agreed-dead stones changes nothing under area scoring). A tiny tie
     break only; a real bias could pass with points still to play for.
2. The page, after two passes: show the stones marked dead with Accept and Dispute buttons. Accept scores with them
   removed. Dispute resumes play under strict Tromp-Taylor (the dispute is settled by capturing).
3. Tests: positions where dimwit should pass instead of capturing hopeless stones; a disputed case played out
   correctly; seki stays alive.

## Constraints
- Self-play stays strict Tromp-Taylor to the bitter end (the user's settled choice); that is what trains the
  ownership head the marking relies on.
- CGOS bots stay strict.
- The ownership head is wrong in exactly the life-and-death blind spots (the drawn John game, same day: dimwit
  judged its own dead left-side group alive), hence the Dispute button.
- Build the engine change into a separate folder (build-play/) so the ladder's build/ is never rebuilt while in use.

## Simpler alternative
Make the page strict Tromp-Taylor (no dead-stone removal at all), matching the engine exactly.
