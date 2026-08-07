import json
import os

_DIR        = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR   = os.path.join(_DIR, "data")
CONFIG_FILE = os.path.join(_DATA_DIR, "aimatchan_config.json")

# Pre-2026 location, read once if no config file exists yet.
_LEGACY_FILE = os.path.expanduser("~/.config/autotrack/settings.json")


def load_config():
    """Load the editor config. Missing keys fall back to defaults; keys we
    don't know about are kept, so nothing written by another build is lost."""
    defaults = {
        # Timeline wheel: True flips the wheel direction.
        # Pan default: wheel up = forward in time (right).
        # Zoom default: ctrl+wheel up = zoom in.
        "wheel_pan_inverted": False,
        "wheel_zoom_inverted": False,
        # Render dialog — remembered between runs.
        "render_preset": 1,          # index into RenderDialog.PRESETS (1440p)
        "render_width": 2560,
        "render_height": 1440,
        "render_smooth": 30,
        "render_limit_preset": 0,    # index into RenderDialog.LIMIT_PRESETS
        "render_limit_sec": 240,
        "render_overlay": False,
        "render_out_dir": "",
    }
    path = CONFIG_FILE if os.path.exists(CONFIG_FILE) else _LEGACY_FILE
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                return {**defaults, **json.load(f)}
        except:
            return defaults
    return defaults


def save_config(data):
    """Save the editor config."""
    try:
        os.makedirs(_DATA_DIR, exist_ok=True)
        with open(CONFIG_FILE, 'w') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"Failed to save config: {e}")
