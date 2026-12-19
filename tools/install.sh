#!/bin/sh
# Installs Bob and its agent skill.
#   Linux x86-64: the native binary.
#   macOS (Intel or Apple Silicon) and other Linux CPUs: the same binary, run through Docker
#   (Docker Desktop, OrbStack or Colima), because Bob's compiler only targets x86-64 Linux.
#   Windows: use tools/install.ps1 in PowerShell instead.
# Usage: curl -fsSL https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.sh | sh
set -eu
BIN="${BOB_DIR:-$HOME/.local/bin}"
URL="${BOB_URL:-https://github.com/bndrwe/bob/releases/latest/download/bob-linux-x86_64}"
# Until there is a release, the binary in the repo (dist/, built from main) is used instead.
DIST="${BOB_DIST_URL:-https://raw.githubusercontent.com/bndrwe/bob/main/dist/bob-linux-x86_64}"
get() { curl -fsSL -o "$1" "$URL" 2>/dev/null || curl -fsSL -o "$1" "$DIST"; }
SKILL_URL="${BOB_SKILL_URL:-https://raw.githubusercontent.com/bndrwe/bob/main/skills/bob/SKILL.md}"
SKILL_DIR="${BOB_SKILL_DIR:-$HOME/.claude/skills/bob}"
mkdir -p "$BIN" "$SKILL_DIR"
curl -fsSL -o "$SKILL_DIR/SKILL.md" "$SKILL_URL"
case "$(uname -s)-$(uname -m)" in
Linux-x86_64 | Linux-amd64)
    get "$BIN/bob"
    chmod +x "$BIN/bob"
    ;;
*)
    if ! command -v docker >/dev/null 2>&1; then
        echo "On this system Bob runs inside Docker. Install Docker Desktop, OrbStack or Colima, start it, then run this again." >&2
        exit 1
    fi
    get "$BIN/bob-linux-x86_64"
    chmod +x "$BIN/bob-linux-x86_64"
    cat >"$BIN/bob" <<'SHIM'
#!/bin/sh
# Runs Bob's Linux binary in a small container. Files under your home folder and the
# current folder are visible to it at the same paths.
D=$(cd "$(dirname "$0")" && pwd)
set -- -v "$HOME:$HOME" -w "$PWD" alpine:3 /usr/local/bin/bob "$@"
case "$PWD/" in "$HOME"/*) ;; *) set -- -v "$PWD:$PWD" "$@" ;; esac
exec docker run --rm -i --platform linux/amd64 -u "$(id -u):$(id -g)" -e HOME="$HOME" \
    -v "$D/bob-linux-x86_64:/usr/local/bin/bob:ro" "$@"
SHIM
    chmod +x "$BIN/bob"
    docker pull -q --platform linux/amd64 alpine:3 >/dev/null
    ;;
esac
"$BIN/bob" version
case ":$PATH:" in *":$BIN:"*) ;; *) echo "Add $BIN to your PATH, e.g.: echo 'export PATH=\"$BIN:\$PATH\"' >> ~/.profile" ;; esac
echo "Bob is installed. The agent skill is in $SKILL_DIR/SKILL.md (for agents other than Claude Code, put it where the agent reads its instructions)."
