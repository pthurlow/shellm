# shellm shell integrations

Bind **Alt+\\** to send the current command line to `shellm` and replace it
with the suggested command.

## Install

Make sure the `shellm` binary is on your `$PATH` first (`cargo install --path .`
from the repo root works).

### zsh
```zsh
echo "source $PWD/shell/shellm.zsh" >> ~/.zshrc
```

### bash
```bash
echo "source $PWD/shell/shellm.bash" >> ~/.bashrc
```

### fish
```fish
echo "source $PWD/shell/shellm.fish" >> ~/.config/fish/config.fish
```

## Usage

Two ways in, same result:

1. **Type and bind** — write your request on the prompt, press **Alt+\\**.
   The widget hands the buffer to `shellm`, you accept or refine in the
   review UI, and the chosen command lands back on the prompt unexecuted
   so you can edit before hitting return.
2. **Explicit call** — `shellm "list big files in this directory"`. Same
   review flow; result is pushed onto the next prompt.

## Alt key gotchas

`Alt+\\` is the sequence `ESC \\`. Some terminals don't send it by default:

- **macOS Terminal.app**: Preferences → Profiles → Keyboard → check
  *"Use Option as Meta key"*.
- **iTerm2**: Preferences → Profiles → Keys → set *Left/Right Option key*
  to *Esc+*.
- **tmux**: usually passes Alt through; if not, add
  `set -g xterm-keys on` or check your `set-window-option -g
  xterm-keys`.

If `Alt+\\` is awkward on your layout, rebind:

- zsh: `bindkey '^X^L' __shellm_widget`
- bash: `bind -x '"\C-x\C-l": __shellm_widget'`
- fish: `bind \cx\cl __shellm_widget`
