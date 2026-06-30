# shellm — bash integration
#
# Source from ~/.bashrc:
#   source /path/to/shellm/shell/shellm.bash
#
# Requires bash 4+ for READLINE_LINE / READLINE_POINT.
#
# Provides:
#   - Alt+\ keybind: send the current readline buffer to shellm and
#     replace it with the suggested command.
#   - `shellm` shell function: explicit invocation; result is pushed
#     onto the next prompt via the readline preinsert hook.

# Default LLM backend for the binary. Override per-invocation with --backend.
# `shellm init` rewrites the value below; sourcing this file directly leaves
# it as ollama. Recognized values: ollama, uzu.
export SHELLM_BACKEND="ollama"

# Buffer for the next prompt, written by the function and read by PROMPT_COMMAND.
__SHELLM_PENDING=""

shellm() {
  local cmd
  cmd=$(command shellm "$@") || return
  __SHELLM_PENDING="$cmd"
}

# Insert any pending suggestion at the start of the next readline cycle.
__shellm_preinsert() {
  if [[ -n $__SHELLM_PENDING ]]; then
    READLINE_LINE="$__SHELLM_PENDING"
    READLINE_POINT=${#READLINE_LINE}
    __SHELLM_PENDING=""
  fi
}

# `bind -x` runs the function before each readline read; cheap no-op when empty.
bind -x '"\C-x\C-s": __shellm_preinsert' 2>/dev/null

# The widget itself: invoked on Alt+\ .
__shellm_widget() {
  local input="$READLINE_LINE"
  if [[ -z $input ]]; then
    return
  fi

  # Save/restore tty in case readline left it in a non-cooked mode.
  local saved
  saved=$(stty -g </dev/tty 2>/dev/null)
  stty sane </dev/tty 2>/dev/null

  local cmd
  cmd=$(command shellm "$input" </dev/tty 2>/dev/tty)
  local rc=$?

  [[ -n $saved ]] && stty "$saved" </dev/tty 2>/dev/null

  if (( rc == 0 )) && [[ -n $cmd ]]; then
    READLINE_LINE="$cmd"
    READLINE_POINT=${#READLINE_LINE}
  fi
}

bind -x '"\e\\": __shellm_widget' 2>/dev/null
