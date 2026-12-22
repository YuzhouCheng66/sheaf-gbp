"""Exact wide-range control for COMPAND.md. See GRID.md."""
import json
from pathlib import Path

import continuous as c
import compand


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    original, aggregate = c.scales, c.reduce
    try:
        c.scales = lambda x: 4.0 * original(x)
        c.reduce = compand.reduce
        panels = [c.run(j) for j in range(2)]
        for panel in panels:
            compand.validate(panel, "uniform")
    finally:
        c.scales, c.reduce = original, aggregate
    Path("grid.json").write_text(json.dumps(panels, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
