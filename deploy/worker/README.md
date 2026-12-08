# Self-play and match workers on other machines

The ladder machine runs a work server (`python/tools/work_server.py`, port 8790). Workers on other machines on the
same network ask it for jobs, play them on their own GPU, and upload the results:

- **Self-play**: games with the ladder's current network and settings (13x13 and 19x19, `--remote-sizes` in
  `runs/mixed/run.sh`). Each generation trains on a fixed number of games per size; finished remote games count
  first, this machine plays the rest, and extra games wait for the next generation. Games from a network more than
  5 generations old are dropped.
- **Matches**: chunks of a gate or check between two networks. Chunks come first, as the ladder waits for them.

The worker needs only Python 3 (no packages) and the engine built for its GPU.

## Linux

You need an NVIDIA GPU with the CUDA toolkit, CMake, a C++20 compiler, Python 3 and `git`.

```
git clone https://github.com/alonamaloh/dimwit.git     # or: git pull, in an existing checkout
cd dimwit
deploy/worker/setup.sh
```

Copy the token from the ladder machine's `runs/mixed/work/token` into a file here (e.g. `~/.dimwit_token`; never
commit it), then:

```
python3 python/tools/selfplay_worker.py --server http://192.168.1.109:8790 \
    --token-file ~/.dimwit_token --engine-dir build-worker
```

## Windows: use WSL2

The engine is built and tested on Linux only, so on Windows run the worker inside WSL2, which passes the GPU through:

1. In PowerShell as administrator: `wsl --install -d Ubuntu`, then restart and open Ubuntu.
2. Keep the NVIDIA driver on the Windows side up to date; do **not** install a Linux GPU driver inside WSL.
3. In Ubuntu, install the CUDA toolkit for WSL (NVIDIA's "WSL-Ubuntu" CUDA repository, package `cuda-toolkit`) and
   the build tools: `sudo apt install build-essential cmake ninja-build git python3`. `nvidia-smi` should list the GPU.
4. Follow the Linux steps above inside Ubuntu.

WSL2 reaches the LAN through Windows, so `http://192.168.1.109:8790` works as it is.

## Running it

- The server decides what each worker plays: which size (the one short of its games for the generation, 19x19 first),
  and how many games per job. Start workers without `--sizes`, `--kinds` or `--games`, so they can do whatever is
  needed; `--sizes 19` or `--kinds selfplay` only restrict a machine that can't do the rest.
- `--workers 8 --batch 128`: the defaults suit a 16 GB GPU; a GPU with less memory (e.g. 12 GB) may need
  `--batch 96`.
- **Stopping**: `touch STOP_WORKER` in the checkout stops it after the current job (a 19x19 self-play job takes about
  45 minutes on an RTX 5080). Remove the file before starting again. Ctrl-C stops at once; the unfinished job is
  lost (an abandoned match chunk is handed out again).
- **CGOS machine**: no GPU work while a CGOS bot plays there. Stop the worker (and wait for its job to end) before
  starting the bot, and the other way around.
- **Updating**: stop the worker, `git pull && deploy/worker/setup.sh`, start it again. The ladder may need a newer
  engine than a worker has, so update workers when the ladder's engine changes.
- The worker keeps downloaded networks and its logs in `worker_cache/` (`engine.log` is the engine's output).
