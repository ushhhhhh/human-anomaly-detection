"""The optimised SimpleTracker must give exactly the same ids and track points as the original.

`_ReferenceTracker` is the pre-optimisation algorithm, kept here verbatim in behaviour: it recomputes the
active tracks from the full list and looks each id up by scanning that list. The new tracker only prunes
tracks that can never match again and indexes them by id, so the outputs must be identical.
"""
import numpy as np
import pytest

from app.detection import Detection, SimpleTracker, Track


class _ReferenceTracker:
    def __init__(self, max_gap_s=1.5, max_speed=4.0, slack=0.5):
        self.max_gap_s, self.max_speed, self.slack = float(max_gap_s), float(max_speed), float(slack)
        self.tracks = []
        self._next = 1

    def update(self, t, people):
        active = [tr for tr in self.tracks if t - tr.last[0] <= self.max_gap_s]
        pairs = []
        for i, d in enumerate(people):
            cx, cy = d.center
            for tr in active:
                _, px, py, ph, _ = tr.last
                dist = np.hypot(cx - px, cy - py) / max(ph, d.height)
                size_ratio = max(ph, d.height) / max(1.0, min(ph, d.height))
                if dist <= self.max_speed * (t - tr.last[0]) + self.slack and size_ratio <= 1.8:
                    pairs.append((dist, i, tr))
        ids = [None] * len(people)
        used = set()
        for dist, i, tr in sorted(pairs, key=lambda p: p[0]):
            if ids[i] is None and tr.track_id not in used:
                ids[i] = tr.track_id
                used.add(tr.track_id)
        for i, d in enumerate(people):
            if ids[i] is None:
                tr = Track(self._next)
                self._next += 1
                self.tracks.append(tr)
                ids[i] = tr.track_id
            tr = next(tr for tr in self.tracks if tr.track_id == ids[i])
            tr.points.append((t, *d.center, d.height, d.score))
        return [int(i) for i in ids]


def _random_sequence(seed, frames=400, dt=0.5):
    """People that walk, leave and re-enter, with jitter, occasional misses and size changes."""
    rng = np.random.default_rng(seed)
    people = {}
    seq = []
    for k in range(frames):
        t = k * dt
        if rng.random() < 0.05 or not people:
            people[len(people) + k * 10] = [rng.uniform(50, 600), rng.uniform(50, 400), rng.uniform(60, 160)]
        dets = []
        for key in list(people):
            x, y, h = people[key]
            x += rng.normal(0, 8); y += rng.normal(0, 5)
            people[key] = [x, y, h]
            if rng.random() < 0.15:          # missed detection
                continue
            if rng.random() < 0.02:          # leaves the scene for good
                del people[key]
                continue
            w = h * rng.uniform(0.35, 0.5) * (1 + rng.normal(0, 0.03))
            dets.append(Detection("person", float(rng.uniform(0.6, 1.0)),
                                  (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
        seq.append((t, dets))
    return seq


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ids_and_track_points_are_identical_to_the_reference(seed):
    new, ref = SimpleTracker(1.5, 4.0), _ReferenceTracker(1.5, 4.0)
    for t, dets in _random_sequence(seed):
        assert new.update(t, dets) == ref.update(t, dets)
    assert [tr.track_id for tr in new.tracks] == [tr.track_id for tr in ref.tracks]
    for a, b in zip(new.tracks, ref.tracks):
        assert a.points == b.points


def test_tracker_rejects_decreasing_times():
    tr = SimpleTracker()
    tr.update(1.0, [])
    with pytest.raises(ValueError, match="must not decrease"):
        tr.update(0.5, [])


def test_stale_tracks_are_dropped_from_the_active_list_only():
    tr = SimpleTracker(max_gap_s=1.0)
    det = Detection("person", 0.9, (0, 0, 10, 40))
    tr.update(0.0, [det])
    tr.update(5.0, [])                       # the first track is now too old to continue
    assert len(tr._active) == 0
    assert len(tr.tracks) == 1               # the record of every track is kept for the people counts
