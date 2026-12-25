#!/bin/sh
# Installs `ont` on macOS or Linux, or brings it up to date:
#   curl --proto '=https' -fsSL https://raw.githubusercontent.com/okkutsuuu/ont/main/install.sh | sh
# It uses uv (https://docs.astral.sh/uv) and gets it first if it is missing. Nothing needs sudo.
# To take it off again: uv tool uninstall ont. Your data stays in ~/.ontivum.
set -eu

main() { # all of it is read before any of it runs, so half a download does nothing
  source=${ONT_SOURCE:-https://github.com/okkutsuuu/ont/archive/refs/heads/main.tar.gz}
  versions=${ONT_VERSIONS:-https://raw.githubusercontent.com/okkutsuuu/ont/main/constraints.txt}
  case $(uname -s) in
  Darwin | Linux) ;;
  *) stop "ont runs on macOS and Linux. On Windows, use it inside WSL." ;;
  esac
  if [ "$(id -u)" = 0 ]; then
    echo "You are root, so ont is installed for root only. It doesn't need sudo." >&2
  fi
  before=$(command -v ont || true)
  PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"
  if ! command -v uv >/dev/null; then
    echo "Getting uv, which installs ont ..."
    script=$(curl --proto '=https' -LsSf https://astral.sh/uv/install.sh)
    sh -c "$script"
  fi
  bin=$(uv tool dir --bin)
  if ! uv tool list 2>/dev/null | grep -q '^ont '; then
    for name in ont ontivum; do
      if [ -e "$bin/$name" ] || [ -L "$bin/$name" ]; then
        stop "Another program is in the way: $bin/$name. Move or remove it, then try again."
      fi
    done
  fi
  echo "Installing ont ..."
  # the versions that were tested, not whatever came out today
  uv tool install --quiet --python 3.13 --compile-bytecode --refresh-package ont \
    --reinstall-package ont --constraints "$versions" "ont @ $source"
  uv tool update-shell --quiet 2>/dev/null || true # so that a new window finds it
  "$bin/ont" --version
  if [ -n "$before" ] && [ "$before" != "$bin/ont" ]; then
    echo "Another program is called ont too: $before. Type ontivum instead." >&2
  fi
  if [ -n "$before" ]; then
    echo "Done. Type ont to start it."
  else
    echo "Done. Open a new terminal window and type ont."
  fi
}

stop() {
  echo "$1" >&2
  exit 1
}

main
