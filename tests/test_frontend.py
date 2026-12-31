"""The showcase page must stay readable: enough contrast and no tiny text."""

import re
from pathlib import Path

CSS = (Path(__file__).parents[1] / "frontend" / "style.css").read_text(encoding="utf-8")
TOKENS = dict(re.findall(r"--([\w-]+): (#[0-9A-Fa-f]{6});", CSS))


def _luminance(color: str) -> float:
    channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(first: str, second: str) -> float:
    light, dark = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def test_text_colors_reach_the_contrast_that_wcag_asks_for():
    for text in ("text", "muted", "accent", "accent-2", "untrained"):
        for ground in ("bg", "surface"):
            assert _contrast(TOKENS[text], TOKENS[ground]) >= 4.5, f"{text} on {ground}"


def test_no_text_is_smaller_than_12_pixels():
    sizes = [float(size) for size in re.findall(r"font-size: ([\d.]+)rem", CSS)]
    assert sizes and min(sizes) >= 0.75
