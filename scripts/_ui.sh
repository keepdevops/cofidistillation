# _ui.sh — coloured log lines and prompts for the interactive install/uninstall scripts.
# Source it; do not execute.

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; BOLD='\033[1m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
ok()      { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }
section() { echo -e "\n${BOLD}═══ $* ═══${NC}"; }

prompt_yn() {   # prompt_yn "Question" y|n  →  returns 0 (yes) or 1 (no)
  local q="$1" def="${2:-y}" hint ans
  [[ "$def" == "y" ]] && hint="Y/n" || hint="y/N"
  read -r -p "  $q [$hint]: " ans </dev/tty
  [[ "${ans:-$def}" =~ ^[Yy] ]]
}

prompt_val() {  # prompt_val "Question" "default"  →  echoes chosen value
  local q="$1" def="$2" ans
  read -r -p "  $q [$def]: " ans </dev/tty
  echo "${ans:-$def}"
}
