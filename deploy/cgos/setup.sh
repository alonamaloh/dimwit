#!/usr/bin/env bash
# Builds the engine and prepares a CGOS bot on this machine. It never connects to the server.
#
#   [SIZE=9] [NET=FILE.bin] [ENGINE_FLAGS="..."] deploy/cgos/setup.sh BOT_NAME [BOT_DIR]
#
# NET picks the network in deploy/cgos. By default it is the one this bot used last time, or
# net.bin for a new bot. SIZE picks the board, 9, 13 or 19, for a new bot: its CGOS server and komi
# follow from it, and the network must be made for that size. ENGINE_FLAGS adds engine options
# to a new bot's config.
#
# Run it again after `git pull` to update the engine and network. An existing config, including
# its password, is kept.
set -euo pipefail

CLIENT_URL=https://github.com/zakki/cgos
CLIENT_COMMIT=25c9536c28aac57a03b763b519f5673dc6ec960c
SERVER_HOST=yss-aya.com

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 BOT_NAME [BOT_DIR]" >&2
  exit 2
fi
NAME=$1
if [[ ! $NAME =~ ^[A-Za-z0-9_.-]{1,32}$ ]]; then
  echo "bot names may use letters, digits, '_', '.' and '-', up to 32 characters" >&2
  exit 2
fi

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BOT=${2:-$ROOT/external/cgos-$NAME}
CLIENT=$ROOT/external/cgos
if [[ $BOT == *[[:space:]]* ]]; then
  echo "the bot directory cannot contain spaces: the client splits its command line on them" >&2
  exit 2
fi
mkdir -p "$BOT"
BOT=$(cd "$BOT" && pwd)
if pgrep -f -- "$BOT/gtp --weights" >/dev/null; then
  echo "this bot is running. Stop it first: touch $BOT/kill.txt" >&2
  exit 1
fi

# An existing config keeps its server, so a different SIZE can't apply to it.
OLD_SIZE=""
if [[ -e $BOT/dimwit.cfg ]]; then
  case $(sed -n 's/^ *ServerPort *= *//p' "$BOT/dimwit.cfg") in
    6809) OLD_SIZE=9 ;;
    6813) OLD_SIZE=13 ;;
    6819) OLD_SIZE=19 ;;
    *) echo "unknown CGOS port in $BOT/dimwit.cfg" >&2; exit 2 ;;
  esac
fi
SIZE=${SIZE:-${OLD_SIZE:-9}}
case $SIZE in
  9) SERVER_PORT=6809 KOMI=7 ;;
  13) SERVER_PORT=6813 KOMI=7.5 ;;
  19) SERVER_PORT=6819 KOMI=7.5 ;;  # 15 minutes per side.
  *) echo "SIZE must be 9, 13 or 19" >&2; exit 2 ;;
esac
if [[ -n $OLD_SIZE && $SIZE != "$OLD_SIZE" ]]; then
  echo "this bot plays ${OLD_SIZE}x${OLD_SIZE}. Use a new name for ${SIZE}x${SIZE}." >&2
  exit 2
fi

NET_FILE=${NET:-}
if [[ -z $NET_FILE && -e $BOT/net.source ]]; then NET_FILE=$(<"$BOT/net.source"); fi
if [[ -z $NET_FILE && $SIZE != 9 ]]; then
  echo "name a ${SIZE}x${SIZE} network in NET: net.bin is for 9x9" >&2
  exit 2
fi
NET_FILE=${NET_FILE:-net.bin}
if [[ ! $NET_FILE =~ ^[A-Za-z0-9_.-]+\.bin$ || ! -f $HERE/$NET_FILE ]]; then
  echo "there is no network $NET_FILE in $HERE" >&2
  exit 2
fi
ENGINE_FLAGS=${ENGINE_FLAGS:-}
flags_pattern='^[A-Za-z0-9 ._=-]*$'
if [[ ! $ENGINE_FLAGS =~ $flags_pattern ]]; then
  echo "ENGINE_FLAGS may use only letters, digits, spaces, '.', '_', '=' and '-'" >&2
  exit 2
fi

echo "Building the engine for this machine's CPU and GPU..."
generator=()
if command -v ninja >/dev/null; then generator=(-G Ninja); fi
cmake -S "$ROOT" -B "$ROOT/build-cgos" "${generator[@]}" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$ROOT/build-cgos" --target gtp

if [[ ! -d $CLIENT/.git ]]; then
  echo "Fetching the CGOS client..."
  git clone --quiet "$CLIENT_URL" "$CLIENT"
  git -C "$CLIENT" checkout --quiet "$CLIENT_COMMIT"
fi
if ! grep -q "Local engine drew" "$CLIENT/client-python/src/cgosclient.py"; then
  git -C "$CLIENT" apply --whitespace=nowarn "$HERE/cgosclient-draw.patch"
fi

chmod 700 "$BOT"
mkdir -p "$BOT/analysis" "$BOT/log" "$BOT/sgf"
install -m 755 "$ROOT/build-cgos/gtp" "$BOT/gtp.new"
mv -f "$BOT/gtp.new" "$BOT/gtp"
install -m 600 "$HERE/$NET_FILE" "$BOT/net.bin.new"
mv -f "$BOT/net.bin.new" "$BOT/net.bin"
echo "$NET_FILE" > "$BOT/net.source"
rm -f "$BOT/kill.txt"  # The client leaves it behind, and it would end the next launch.

if [[ -e $BOT/dimwit.cfg ]]; then
  echo "Keeping the existing config."
  if [[ -n $ENGINE_FLAGS ]]; then
    echo "ENGINE_FLAGS only apply to a new config, so they were not added." >&2
  fi
else
  read -rsp "CGOS password for $NAME: " PASSWORD
  echo >&2
  if [[ -z $PASSWORD ]]; then
    echo "the password cannot be empty" >&2
    exit 1
  fi
  # The default tree limit is 8 GB. Leave most of the memory free on smaller machines.
  memory_kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
  tree_limit=""
  if (( memory_kb < 20 * 1024 * 1024 )); then
    tree_limit=" --max-tree-gb $(( memory_kb * 2 / 5 / 1024 / 1024 > 0 ? memory_kb * 2 / 5 / 1024 / 1024 : 1 ))"
  fi
  umask 077
  cat > "$BOT/dimwit.cfg.new" <<EOF
Common:
  KillFile = $BOT/kill.txt
  LogFile = $BOT/log/cgos.log

GTPEngine:
  Name = $NAME
  CommandLine = $BOT/gtp --weights $BOT/net.bin --size $SIZE --komi $KOMI --win-weight 20 --seed 1 --ponder 1$tree_limit${ENGINE_FLAGS:+ $ENGINE_FLAGS} --analysis-dir $BOT/analysis --send-analysis 1
  ServerHost = $SERVER_HOST
  ServerPort = $SERVER_PORT
  ServerUser = $NAME
  ServerPassword = $PASSWORD
  NumberOfGames = 5
  SGFDirectory = $BOT/sgf
  LogFile = $BOT/log/engine.log
EOF
  mv "$BOT/dimwit.cfg.new" "$BOT/dimwit.cfg"
fi

cat <<EOF

Ready for ${SIZE}x${SIZE} with network $NET_FILE. Nothing has connected to CGOS.
  Start:  cd $BOT && python3 $CLIENT/client-python/src/cgosclient.py dimwit.cfg
  Stop after the current game:  touch $BOT/kill.txt
  Viewer: python3 $ROOT/python/tools/watch.py --dir $BOT/analysis
EOF
