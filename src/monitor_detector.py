import re
import subprocess


class Monitor:
    """Represents a connected display with its position in the virtual desktop."""

    def __init__(self, name, x, y, width, height, is_primary=False):
        self.name = name
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.is_primary = is_primary

    @property
    def center(self):
        return (self.x + self.width // 2, self.y + self.height // 2)

    def contains_point(self, px, py):
        return self.x <= px < self.x + self.width and self.y <= py < self.y + self.height

    def __repr__(self):
        tag = " primary" if self.is_primary else ""
        return f"Monitor({self.name}, {self.width}x{self.height}+{self.x}+{self.y}{tag})"


def get_monitors():
    """Query xrandr for connected monitors and their layout."""
    try:
        output = subprocess.check_output(["xrandr", "--query"], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(
            "xrandr not available. AutoTabSwitcher requires an X11 session."
        ) from exc

    monitors = []
    pattern = re.compile(
        r"^(\S+)\s+connected\s+(primary\s+)?(\d+)x(\d+)\+(\d+)\+(\d+)",
        re.MULTILINE,
    )

    for m in pattern.finditer(output):
        monitors.append(
            Monitor(
                name=m.group(1),
                x=int(m.group(5)),
                y=int(m.group(6)),
                width=int(m.group(3)),
                height=int(m.group(4)),
                is_primary=m.group(2) is not None,
            )
        )

    if not monitors:
        raise RuntimeError("No connected monitors found via xrandr.")

    return monitors
