"""Objective 1 - from frame scores to abnormal EVENTS.

    smoothed scores --(threshold)--> binary frame mask
                    --(merge gaps < merge_gap)--> fewer, longer runs
                    --(drop runs < min_event_length)--> detected events
Events are 0-based inclusive (start_frame, end_frame) intervals.
"""
from __future__ import annotations

import numpy as np

from src.data.annotations import labels_to_intervals


def threshold_scores(scores: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(scores) >= threshold).astype(np.int8)


def merge_close_events(events: list[tuple[int, int]], merge_gap: int) -> list[tuple[int, int]]:
    """Join events separated by fewer than `merge_gap` normal frames."""
    if not events:
        return []
    merged = [list(events[0])]
    for s, e in events[1:]:
        if s - merged[-1][1] - 1 < merge_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(int(s), int(e)) for s, e in merged]


def remove_short_events(events: list[tuple[int, int]], min_length: int) -> list[tuple[int, int]]:
    return [(s, e) for s, e in events if e - s + 1 >= min_length]


def detect_events(scores: np.ndarray, threshold: float, min_event_length: int = 1,
                  merge_gap: int = 0) -> list[tuple[int, int]]:
    events = labels_to_intervals(threshold_scores(scores, threshold))
    events = merge_close_events(events, merge_gap)
    return remove_short_events(events, min_event_length)


def events_to_mask(events: list[tuple[int, int]], n_frames: int) -> np.ndarray:
    m = np.zeros(n_frames, np.int8)
    for s, e in events:
        m[s:e + 1] = 1
    return m
