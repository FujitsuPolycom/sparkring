#!/usr/bin/env bash
# Install the SparkRing operator command on a blank DGX Spark.
set -euo pipefail

REPOSITORY="https://github.com/FujitsuPolycom/sparkring.git"
REF="main"
INSTALL_DIR="${HOME}/.local/share/sparkring"
BIN_DIR="${HOME}/.local/bin"
ASSUME_YES=0

usage() {
  cat <<'EOF'
usage: bash bootstrap.sh [--ref BRANCH_TAG_OR_COMMIT] [--install-dir DIR] [--yes]

Downloads SparkRing, verifies local prerequisites, and installs the
`sparkring` command under ~/.local/bin. It does not configure networking or
contact another Spark.
EOF
}

while (($#)); do
  case "$1" in
    --ref)
      REF=${2:?--ref requires a value}
      shift 2
      ;;
    --install-dir)
      INSTALL_DIR=${2:?--install-dir requires a value}
      shift 2
      ;;
    --yes)
      ASSUME_YES=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ $(uname -m) != aarch64 ]]; then
  echo "SparkRing installs on DGX Spark (ARM64) hosts; this host is $(uname -m)." >&2
  exit 1
fi

for command_name in git python3 ssh ssh-keygen ssh-keyscan ssh-copy-id; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "missing required command: $command_name" >&2
    exit 1
  fi
done

if ! python3 -c 'import yaml' >/dev/null 2>&1; then
  echo "PyYAML is required (Ubuntu package: python3-yaml)."
  if ((ASSUME_YES == 0)); then
    if ! { : </dev/tty; } 2>/dev/null; then
      echo "Cannot prompt for confirmation without a terminal; re-run with --yes or install python3-yaml first." >&2
      exit 1
    fi
    answer=""
    read -r -p "Install python3-yaml with apt? Type yes: " answer </dev/tty || true
    if [[ ${answer,,} != yes ]]; then
      echo "installation cancelled" >&2
      exit 1
    fi
  fi
  sudo apt-get update
  sudo apt-get install -y python3-yaml
fi

if [[ -e "$INSTALL_DIR" ]]; then
  if [[ ! -d "$INSTALL_DIR/.git" ]]; then
    echo "refusing to replace non-git path: $INSTALL_DIR" >&2
    exit 1
  fi
  if [[ -n $(git -C "$INSTALL_DIR" status --porcelain) ]]; then
    echo "refusing to update dirty managed checkout: $INSTALL_DIR" >&2
    exit 1
  fi
  # A single-branch clone's fetch configuration excludes other branches.
  # Fetch the requested commit, branch or tag explicitly before selecting it.
  if [[ "$REF" =~ ^[0-9a-f]{40}$ ]]; then
    git -C "$INSTALL_DIR" fetch origin "$REF"
    git -C "$INSTALL_DIR" checkout --detach "$REF"
  elif git -C "$INSTALL_DIR" ls-remote --exit-code --heads origin "refs/heads/$REF" >/dev/null; then
    git -C "$INSTALL_DIR" fetch origin "refs/heads/$REF:refs/remotes/origin/$REF"
    git -C "$INSTALL_DIR" checkout -B "$REF" "origin/$REF"
  else
    git -C "$INSTALL_DIR" fetch origin "refs/tags/$REF:refs/tags/$REF"
    git -C "$INSTALL_DIR" checkout --detach "refs/tags/$REF"
  fi
else
  mkdir -p "$(dirname "$INSTALL_DIR")"
  if [[ "$REF" =~ ^[0-9a-f]{40}$ ]]; then
    git init "$INSTALL_DIR"
    git -C "$INSTALL_DIR" remote add origin "$REPOSITORY"
    git -C "$INSTALL_DIR" fetch origin "$REF"
    git -C "$INSTALL_DIR" checkout --detach "$REF"
  else
    git clone --branch "$REF" --single-branch "$REPOSITORY" "$INSTALL_DIR"
  fi
fi

mkdir -p "$BIN_DIR"
launcher="$BIN_DIR/sparkring"
if [[ -x /usr/bin/sparkring ]]; then
  echo "Warning: /usr/bin/sparkring (installed Debian package) is already present." >&2
  if [[ -L "$launcher" ]] && [[ $(readlink "$launcher") == "$INSTALL_DIR/scripts/sparkring.py" ]]; then
    rm -f "$launcher"
    echo "Removed $launcher so it does not shadow /usr/bin/sparkring." >&2
  elif [[ -f "$launcher" ]] && grep -Fq "$INSTALL_DIR/scripts/sparkring.py" "$launcher" 2>/dev/null; then
    rm -f "$launcher"
    echo "Removed $launcher so it does not shadow /usr/bin/sparkring." >&2
  elif [[ -e "$launcher" || -L "$launcher" ]]; then
    echo "Warning: $launcher exists and may shadow /usr/bin/sparkring when $BIN_DIR precedes /usr/bin in PATH." >&2
  fi
  echo "Skipping $launcher creation; use /usr/bin/sparkring (or 'sparkring') for the installed package." >&2
else
  if [[ -L "$launcher" ]]; then
    if [[ $(readlink "$launcher") == "$INSTALL_DIR/scripts/sparkring.py" ]]; then
      rm "$launcher"
    else
      backup="$launcher.before-sparkring-bootstrap-$(date -u +%Y%m%dT%H%M%SZ)"
      mv "$launcher" "$backup"
      echo "backed up existing launcher symlink to $backup"
    fi
  elif [[ -e "$launcher" ]]; then
    backup="$launcher.before-sparkring-bootstrap-$(date -u +%Y%m%dT%H%M%SZ)"
    mv "$launcher" "$backup"
    echo "backed up existing launcher to $backup"
  fi
  # The launcher runs the tracked script through python3, so the checkout keeps
  # its committed file modes and stays clean for later --ref updates.
  printf '#!/usr/bin/env bash\nexec python3 %q "$@"\n' \
    "$INSTALL_DIR/scripts/sparkring.py" > "$launcher"
  chmod 0755 "$launcher"
fi

echo
echo "SparkRing installed at $INSTALL_DIR"
echo "Checkout revision: $(git -C "$INSTALL_DIR" rev-parse HEAD)"
echo "Run repository commands from: cd $INSTALL_DIR"
if [[ -x /usr/bin/sparkring ]]; then
  echo "Packaged command in use: /usr/bin/sparkring"
else
  echo "Command installed at $launcher"
  case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *) echo "Add this to your shell profile: export PATH=\"${BIN_DIR}:\$PATH\"" ;;
  esac
fi
echo
echo "Check this Spark first:"
echo "  sparkring host check"
echo
echo "This checkout runs host checks, Ring Doctor and the manual profile guides."
echo "One-command installation (sudo sparkring install) runs only from the"
echo "SparkRing Debian package; see:"
echo "  $INSTALL_DIR/docs/operations/install.md"
echo "While $BIN_DIR precedes /usr/bin in PATH, 'sparkring' without sudo runs"
echo "this checkout; run /usr/bin/sparkring to use an installed package."
