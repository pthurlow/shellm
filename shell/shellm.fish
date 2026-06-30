# shellm — fish integration
#
# Install:
#   cp shell/shellm.fish ~/.config/fish/functions/shellm.fish
#   echo "source /path/to/shellm/shell/shellm.fish" >> ~/.config/fish/config.fish
#
# Provides:
#   - Alt+\ keybind: send the current commandline to shellm and
#     replace it with the suggested command.
#   - `shellm` function: explicit invocation; result is loaded into
#     the commandline buffer.

# Default LLM backend for the binary. Override per-invocation with --backend.
# `shellm init` rewrites the value below; sourcing this file directly leaves
# it as ollama. Recognized values: ollama, uzu.
set -gx SHELLM_BACKEND ollama

function shellm
    set -l cmd (command shellm $argv)
    or return $status
    if test -n "$cmd"
        commandline -r -- $cmd
    end
end

function __shellm_widget
    set -l input (commandline)
    if test -z "$input"
        return
    end

    # fish releases the tty for external commands automatically, so no
    # stty dance is needed — the child gets a cooked-mode terminal.
    set -l cmd (command shellm "$input" </dev/tty 2>/dev/tty)
    set -l rc $status

    if test $rc -eq 0; and test -n "$cmd"
        commandline -r -- $cmd
    end
    commandline -f repaint
end

# `\e\\` = ESC + backslash = Alt+\
bind \e\\ __shellm_widget
# Also bind in insert mode if vi keybindings are active.
if bind -M insert >/dev/null 2>&1
    bind -M insert \e\\ __shellm_widget
end
