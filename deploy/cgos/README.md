# Running the bot on CGOS from another machine

`net.bin` here is the network the CGOS bot plays with. The setup script builds the engine for
the local CPU and GPU, fetches the CGOS client with our draw fix, and writes a private config.

You need an NVIDIA GPU with the CUDA toolkit, CMake, a C++20 compiler, Python 3 and `git`.

```
git clone https://github.com/alonamaloh/dimwit.git
cd dimwit
deploy/cgos/setup.sh BOT_NAME
```

The script asks for the CGOS password and stores it only in the bot's `dimwit.cfg`, which git
ignores. It prints the commands to start the bot, stop it after the current game, and open the
local viewer.

To update, stop the bot, then run `git pull && deploy/cgos/setup.sh BOT_NAME`.

To play a different network from this directory, name it in `NET` the first time. Later runs
keep using it. `ENGINE_FLAGS` adds engine options when the config is first written:

```
NET=net_00437_k20.bin ENGINE_FLAGS="--policy-temperature 1.4 --uniform-prior 0.02" \
    deploy/cgos/setup.sh dimwit-437
```

Networks with the final-margin head, for `--win-weight 20`:

- `net_00375_k20.bin` (bot dimwit-375): 14 blocks, 96 channels, trained through generation 374.
- `net_00437_k20.bin` (bot dimwit-437): 14 blocks, 128 channels, trained through generation 435,
  with the head the ladder trained alongside it, C = 3.383. About 20% slower per visit than
  net_00375.

- Run a given bot name on only one machine at a time.
- Use a new name when the network or the hardware changes, because CGOS ratings assume that a
  name keeps the same strength.
- Don't train or run other GPU work on the machine while the bot plays. It would take time from
  the bot's clock.
