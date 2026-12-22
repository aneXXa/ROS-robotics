"""Parse a live trial-skip request from the second terminal."""

from __future__ import annotations

from typing import Optional

TRIAL_ORDER = (
    'traffic_light',
    'accel_brake',
    'bumps_zigzag',
    'construction',
    'parking',
    'barrier',
    'finish',
)

# Empty data and these words skip the trial the mission is in now.
CURRENT_WORDS = frozenset({'', 'current'})


def parse_skip_request(raw: Optional[str]) -> Optional[str]:
    """Return 'current', a trial name, or None when the name is unknown."""
    text = '' if raw is None else str(raw).strip()
    if text in CURRENT_WORDS:
        return 'current'
    if text in TRIAL_ORDER:
        return text
    return None
