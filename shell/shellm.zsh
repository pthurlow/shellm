# shellm — zsh integration
#
# Source from ~/.zshrc:
#   source /path/to/shellm/shell/shellm.zsh
#
# Provides:
#   - Alt+\ keybind: send the current command line to shellm and
#     replace it with the suggested command.
#   - `shellm` shell function: explicit invocation; result is pushed
#     onto the prompt buffer via `print -z`.

# Default LLM backend for the binary. Override per-invocation with --backend.
# `shellm init` rewrites the value below; sourcing this file directly leaves
# it as ollama. Recognized values: ollama, uzu.
export SHELLM_BACKEND="ollama"

# Explicit invocation: `shellm "list big files"` puts the result on the prompt.
shellm() {
  local cmd
  cmd=$(command shellm "$@") || return
  [[ -n $cmd ]] && print -z -- "$cmd"
}

# ZLE widget: use the current buffer as the prompt for shellm.
__shellm_widget() {
  local input="$BUFFER"
  if [[ -z $input ]]; then
    zle -M "shellm: type something first"
    return 0
  fi

  # ZLE keeps the tty in raw mode; the shellm review UI uses cooked-mode
  # line reads, so save the termios state, hand a sane tty to the child,
  # and restore on return.
  local saved
  saved=$(stty -g </dev/tty 2>/dev/null)
  stty sane </dev/tty 2>/dev/null

  local cmd
  cmd=$(command shellm "$input" </dev/tty 2>/dev/tty)
  local rc=$?

  [[ -n $saved ]] && stty "$saved" </dev/tty 2>/dev/null

  if (( rc == 0 )) && [[ -n $cmd ]]; then
    BUFFER="$cmd"
    CURSOR=${#BUFFER}
  fi
  zle reset-prompt
}
zle -N __shellm_widget

# Bind Alt+\ . On macOS Terminal/iTerm, enable "Use Option as Meta key"
# (or remap to a different combo with: bindkey '^X^L' __shellm_widget).
bindkey '\e\\' __shellm_widget
