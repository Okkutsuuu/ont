#!/bin/sh
# Installs `ont`, short for `ontivum`, from this folder, or installs it again after an update.
# The copy that runs does not need the folder; `ont update` does.
set -eu
cd "$(dirname "$0")/.."

before=$(command -v ont || true)
uv=$(PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin" command -v uv || true)
if [ -z "$uv" ]; then
  echo "This needs uv. Get it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

echo "Installing ont ..."
install() {
  "$uv" tool install --quiet --compile-bytecode --reinstall-package ont "$@" \
    --constraints constraints.txt .
}
# It was called firm-engine once. Everything is fetched before that copy goes, and what uv takes
# away with it, the command itself, is put back.
if "$uv" tool list 2>/dev/null | grep -q '^firm-engine '; then
  install --force
  "$uv" tool uninstall --quiet firm-engine
  install --force
else
  install
fi
"$uv" tool update-shell --quiet || true # so that a new window finds it

# The first people to try it kept its data here. The old name goes on working.
if [ -d "$HOME/.ontivum-try" ] && [ ! -e "$HOME/.ontivum" ]; then
  mv "$HOME/.ontivum-try" "$HOME/.ontivum"
  ln -s .ontivum "$HOME/.ontivum-try"
fi

ont=$("$uv" tool dir --bin)/ont
"$ont" --version
if [ -n "$before" ] && [ "$before" != "$ont" ]; then
  echo "Another program is called ont too: $before. Type ontivum instead." >&2
fi
echo "Done. Type ont to start it, and ont update to get the newest version."
