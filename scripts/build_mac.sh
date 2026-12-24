#!/usr/bin/env bash
# Build the macOS DMG on a local Mac, the same way the GitHub Actions job does.
# Use it when the Actions macOS job fails (for example, no hosted runner was available).
#
#   scripts/build_mac.sh                  build dist/local-mac/HSpatialStudio-<version>-macos-arm64.dmg
#   scripts/build_mac.sh --upload v0.5.1  build, then attach the DMG to that existing GitHub release
#   scripts/build_mac.sh --update-lock    install the newest allowed packages and rewrite app/requirements-macos.lock
#   scripts/build_mac.sh --packages DIR --engine-sha256 HEX
#                                         take the Brush engine archive from DIR instead of the release (it must have this sha256),
#                                         and run the hand-out check; cannot be combined with --upload
#
# Clean build:
#   - builds from `git archive HEAD` in a new temporary folder, so uncommitted and local-only files never get in
#   - new virtual environment from python.org Python 3.14.11 (not conda), packages pinned by app/requirements-macos.lock
#   - minimal environment variables (no PYTHONPATH, conda or pyenv)
#   - same steps as Actions: build.py --engines --installer (COLMAP + H-Spatial Brush release), then the same smoke test
#   - fails if the app contains this computer's home folder path or user name
set -euo pipefail

UPLOAD_TAG=""
UPDATE_LOCK=0
PACKAGES=""
ENGINE_SHA=""
while [ $# -gt 0 ]; do
  case "$1" in
    --upload) UPLOAD_TAG="${2:?--upload needs a tag, e.g. v0.5.1}"; shift 2 ;;
    --update-lock) UPDATE_LOCK=1; shift ;;
    --packages) PACKAGES="${2:?--packages needs a folder}"; shift 2 ;;
    --engine-sha256) ENGINE_SHA="${2:?--engine-sha256 needs the sha256 of the engine archive}"; shift 2 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOCK="$REPO/app/requirements-macos.lock"
PY="${HS_PYTHON:-/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14}"

[ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] || { echo "needs an Apple silicon Mac" >&2; exit 1; }
[ -x "$PY" ] || { echo "Python 3.14 from python.org not found at $PY (set HS_PYTHON)" >&2; exit 1; }
"$PY" -c 'import sys; assert sys.version_info[:3] == (3, 14, 11), sys.version' || { echo "need Python 3.14.11" >&2; exit 1; }
if [ -n "$PACKAGES" ]; then
  [ -z "$UPLOAD_TAG" ] || { echo "--packages cannot be combined with --upload" >&2; exit 2; }
  [ -n "$ENGINE_SHA" ] || { echo "--packages needs --engine-sha256" >&2; exit 2; }
  PACKAGES="$(cd "$PACKAGES" && pwd)"
  ENGINE="$PACKAGES/hs-brush-cli-aarch64-apple-darwin.tar.xz"
  [ -f "$ENGINE" ] || { echo "no engine archive in $PACKAGES" >&2; exit 1; }
  GOT="$(shasum -a 256 "$ENGINE" | cut -d' ' -f1)"
  [ "$GOT" = "$ENGINE_SHA" ] || { echo "engine archive sha256 is $GOT, not $ENGINE_SHA" >&2; exit 1; }
elif [ -n "$ENGINE_SHA" ]; then
  echo "--engine-sha256 needs --packages" >&2; exit 2
fi
if [ -n "$UPLOAD_TAG" ]; then
  command -v gh >/dev/null || { echo "gh (GitHub CLI) is needed for --upload" >&2; exit 1; }
  gh release view "$UPLOAD_TAG" -R harangdrone/H-SpatialStudio >/dev/null || { echo "release $UPLOAD_TAG not found" >&2; exit 1; }
fi
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
  echo "note: uncommitted changes are NOT in this build (building HEAD $(git -C "$REPO" rev-parse --short HEAD))"
fi

W="$(mktemp -d /tmp/hsbuild.XXXXXX)"
APP=
trap '{ [ -z "$APP" ] || kill "$APP" 2>/dev/null || true; }; rm -rf "$W"' EXIT   # a failed smoke test must not leave the app running
mkdir "$W/src"
git -C "$REPO" archive HEAD | tar -x -C "$W/src"
[ -f "$LOCK" ] && cp "$LOCK" "$W/src/app/requirements-macos.lock"
cd "$W/src"

# Minimal environment: nothing from this user's shell profile, conda or pyenv
CLEAN=(env -i "HOME=$HOME" "PATH=/usr/bin:/bin:/usr/sbin:/sbin" "LANG=en_US.UTF-8" "PYTHONIOENCODING=utf-8" "TMPDIR=$W/")
[ -z "$PACKAGES" ] || CLEAN+=("HD_PACKAGES=$PACKAGES" "HD_RELEASE=1")
"${CLEAN[@]}" "$PY" -m venv "$W/venv"
VPY="$W/venv/bin/python"
"${CLEAN[@]}" "$VPY" -m pip install -q --upgrade pip
if [ "$UPDATE_LOCK" = 1 ] || [ ! -f app/requirements-macos.lock ]; then
  "${CLEAN[@]}" "$VPY" -m pip install -q -r app/requirements.txt pyinstaller certifi
  "${CLEAN[@]}" "$VPY" -m pip freeze --exclude pip | sort > "$LOCK"
  echo "wrote $LOCK — commit it"
else
  "${CLEAN[@]}" "$VPY" -m pip install -q -r app/requirements-macos.lock
  # the lock must cover app/requirements.txt — 0.6.0 shipped without onnxruntime because the lock was older than it
  MISS="$("${CLEAN[@]}" "$VPY" -m pip install --dry-run -r app/requirements.txt 2>&1 | grep -i '^Would install' || true)"
  [ -z "$MISS" ] || { echo "app/requirements-macos.lock is missing packages from app/requirements.txt ($MISS) — run with --update-lock" >&2; exit 1; }
fi

# python.org Python has no root certificates until "Install Certificates" is run — use certifi's bundle for downloads
CLEAN+=("SSL_CERT_FILE=$("$VPY" -m certifi)")

echo "== build"
(cd app && "${CLEAN[@]}" "$VPY" build.py --engines --installer)
VER="$("$VPY" -c 'import re;print(re.search(r"VERSION = \"([^\"]+)\"", open("app/studio.py", encoding="utf-8").read()).group(1))')"
DMG="dist/HSpatialStudio-$VER-macos-arm64.dmg"
[ -f "$DMG" ] || { echo "DMG not made: $DMG" >&2; exit 1; }

echo "== check for personal paths"
LEAK=0
for s in "$HOME" "/Users/$(id -un)/" "$REPO"; do
  if grep -rlaF -- "$s" dist/HSpatialStudio.app >"$W/leak.txt" 2>/dev/null; then
    echo "found '$s' in:" >&2; head -20 "$W/leak.txt" >&2; LEAK=1
  fi
done
[ "$LEAK" = 0 ] || { echo "personal path found in the app — not using this build" >&2; exit 1; }

echo "== smoke test (same as Actions)"
H=dist/HSpatialStudio.app/Contents/MacOS
C=$(ls $H/engines/colmap/bin/colmap 2>/dev/null || find $H/engines/colmap -name colmap -type f | head -1)
"$C" help | head -3 || true
B=$(find $H/engines/brush -iname 'brush-cli*' -type f | head -1)
"$B" --help | grep -q -- "--exposure-compensation"
PORT=8797
"$H/HSpatialStudio" --no-window --port $PORT >"$W/app.log" 2>&1 &
APP=$!
ok=0
for i in $(seq 1 60); do curl -sf "http://127.0.0.1:$PORT/api/state" -o "$W/state.json" && { ok=1; break; }; sleep 1; done
[ "$ok" = 1 ] || { kill $APP 2>/dev/null; cat "$W/app.log" >&2; echo "app did not answer" >&2; exit 1; }
PV="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' dist/HSpatialStudio.app/Contents/Info.plist)"
[ "$PV" = "$VER" ] || { echo "Info.plist version $PV is not $VER" >&2; exit 1; }
"$VPY" -c "import json,sys;s=json.load(open(sys.argv[1],encoding='utf-8'));e=s['engines'];print('version',s['version'],'colmap',e['colmap'],'brush',e['brush']);assert s['version']==sys.argv[2] and e['colmap'] and e['brush'] and e['media']" "$W/state.json" "$VER"
curl -sf "http://127.0.0.1:$PORT/" -o "$W/index.html" && grep -q "H-Spatial Studio" "$W/index.html"
curl -sf "http://127.0.0.1:$PORT/viewer.html" -o "$W/viewer.html" && grep -q "SplatMesh" "$W/viewer.html"
kill $APP 2>/dev/null || true
wait $APP 2>/dev/null || true

OUT="$REPO/dist/local-mac"
mkdir -p "$OUT"
cp "$DMG" "$OUT/"
"$VPY" -m pip freeze --exclude pip | sort > "$OUT/build-env-$VER.txt"
shasum -a 256 "$OUT/$(basename "$DMG")" | tee "$OUT/$(basename "$DMG").sha256"
echo "made: $OUT/$(basename "$DMG") (from $(git -C "$REPO" rev-parse --short HEAD))"

if [ -n "$UPLOAD_TAG" ]; then
  case "$UPLOAD_TAG" in v"$VER") ;; *) echo "tag $UPLOAD_TAG does not match version $VER" >&2; exit 1 ;; esac
  gh release upload "$UPLOAD_TAG" "$OUT/$(basename "$DMG")" --clobber -R harangdrone/H-SpatialStudio
  echo "uploaded to release $UPLOAD_TAG"
fi
