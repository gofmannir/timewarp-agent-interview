#!/usr/bin/env bash
# One-shot, idempotent setup for the TimeWarp interview workspace.
#
# Differences from upstream `timewarp/setup.sh` (which assumes conda):
#   * uv + a project-local .venv (Python 3.11) instead of a conda env
#   * a project-local Temurin JDK 21 in .tools/ instead of `conda install openjdk`
#     (pyserini, which powers the shop's search, needs Java 21)
#   * the webshop search index is built here rather than via conda-only setup.sh
# Re-running skips everything that is already in place.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
REPO="$ROOT/timewarp"
UPSTREAM="https://github.com/sparklabutah/timewarp"
UPSTREAM_COMMIT="4978e690ef2ad33d81a4a0c043da3f80588902a0"   # pinned so everyone gets the same dataset
HF="https://huggingface.co/datasets/sparklabutah/timewarp-env-data/resolve/main"
PY="$ROOT/.venv/bin/python"

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "missing required tool: $1 ($2)"; exit 1; }; }
need git "https://git-scm.com"; need curl ""; need uv "https://docs.astral.sh/uv/"

fetch() {  # fetch <url> <dest>   (resumable, atomic)
  local url="$1" dest="$2"
  if [ -s "$dest" ]; then echo "have $(basename "$dest")"; return; fi
  mkdir -p "$(dirname "$dest")"
  echo "downloading $(basename "$dest")"
  curl -L --fail --retry 10 --retry-all-errors --retry-delay 5 -C - --progress-bar -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

say "1/7 upstream repo @ ${UPSTREAM_COMMIT:0:8}"
if [ ! -d "$REPO/.git" ]; then
  git clone --quiet "$UPSTREAM" "$REPO"
fi
git -C "$REPO" cat-file -e "$UPSTREAM_COMMIT" 2>/dev/null || git -C "$REPO" fetch --quiet origin
git -C "$REPO" checkout --quiet "$UPSTREAM_COMMIT"

say "2/7 python 3.11 venv + dependencies"
if [ ! -x "$PY" ]; then uv venv --python 3.11 --seed "$ROOT/.venv"; fi
if ! "$PY" -c "import pyserini, flask, spacy, mwparserfromhell" 2>/dev/null; then
  # environment.yml is upstream's source of truth; take its pip section as-is
  "$PY" - <<'EOF' > "$ROOT/.venv/requirements.upstream.txt"
import pathlib
for l in pathlib.Path("timewarp/environment.yml").read_text().splitlines():
    if l.startswith("      - "):
        print(l.strip()[2:])
EOF
  uv pip install --quiet --python "$PY" -r "$ROOT/.venv/requirements.upstream.txt"
fi
if ! "$PY" -c "import browsergym.timewarp" 2>/dev/null; then
  # environment.yml omits browsergym; requirements.txt lists it. Installing it
  # pins playwright to 1.44, so it must come after the base set.
  uv pip install --quiet --python "$PY" -r "$REPO/requirements.txt" -e "$REPO" pytest
fi
"$PY" -c "import spacy; spacy.load('en_core_web_sm')" 2>/dev/null || "$PY" -m spacy download en_core_web_sm >/dev/null

# make `import twkit` work from any script (registers the workspace root with the venv)
"$PY" - "$ROOT" <<'EOF2'
import site, sys, pathlib
pathlib.Path(site.getsitepackages()[0], "twkit_workspace.pth").write_text(sys.argv[1] + "\n")
EOF2

say "3/7 playwright chromium"
"$PY" -m playwright install chromium

say "4/7 Java 21 (project-local)"
if ! ls "$ROOT"/.tools/jdk21/bin/java "$ROOT"/.tools/jdk21/Contents/Home/bin/java >/dev/null 2>&1; then
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)  P="mac/aarch64" ;;  Darwin-x86_64) P="mac/x64" ;;
    Linux-x86_64)  P="linux/x64" ;;    Linux-aarch64|Linux-arm64) P="linux/aarch64" ;;
    *) echo "unsupported platform $(uname -s)-$(uname -m): install JDK 21 and set JAVA_HOME"; exit 1 ;;
  esac
  mkdir -p "$ROOT/.tools/jdk21"
  curl -L --fail --retry 3 --progress-bar -o "$ROOT/.tools/jdk21.tar.gz" \
    "https://api.adoptium.net/v3/binary/latest/21/ga/$P/jdk/hotspot/normal/eclipse"
  tar -xzf "$ROOT/.tools/jdk21.tar.gz" -C "$ROOT/.tools/jdk21" --strip-components=1
  rm -f "$ROOT/.tools/jdk21.tar.gz"
fi
JAVA_HOME="$(ls -d "$ROOT"/.tools/jdk21/Contents/Home "$ROOT"/.tools/jdk21 2>/dev/null | while read d; do [ -x "$d/bin/java" ] && echo "$d" && break; done)"
export JAVA_HOME
"$JAVA_HOME/bin/java" -version 2>&1 | head -1

say "5/7 environment data (Hugging Face: sparklabutah/timewarp-env-data)"
fetch "$HF/wiki_index.pkl" "$REPO/env/wiki/wiki_index.pkl"
fetch "$HF/news_index.pkl" "$REPO/env/news/news_index.pkl"
for f in items_shuffle_1000.json items_ins_v2_1000.json items_human_ins.json; do
  fetch "$HF/webshop/$f" "$REPO/env/webshop/data/$f"
done

say "6/7 webshop search index"
SE="$REPO/env/webshop/search_engine"
if [ ! -d "$SE/indexes" ] || [ ! -d "$SE/indexes_1k" ]; then
  ( cd "$SE" && mkdir -p resources resources_100 resources_1k resources_100k indexes \
    && PATH="$ROOT/.venv/bin:$PATH" "$PY" convert_product_file_format.py >/dev/null \
    && PATH="$ROOT/.venv/bin:$PATH" bash run_indexing.sh >/dev/null 2>&1 )
else
  echo "index already built"
fi

say "7/7 sanity"
"$PY" tools/twctl.py doctor
echo
echo "Setup complete. Next: make up VERSION=1 && make status"
