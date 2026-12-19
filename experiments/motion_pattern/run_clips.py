"""Run the exploratory motion-pattern analysis on the local clips and write results (read-only on videos).

Usage:  python -m experiments.motion_pattern.run_clips
Outputs go to datasets/fight_experiment/motion/ (git-ignored): one JSON per clip plus a summary.
"""
import json
import os
import sys
from pathlib import Path

from experiments.motion_pattern import motion_patterns as mp

# Folder that holds the fights/, walking/ and sitting/ clip folders. Set HAD_VIDEO_ROOT to override;
# the default is the folder that contains the project. No personal path is committed here.
ROOT = Path(os.environ.get("HAD_VIDEO_ROOT") or Path(__file__).resolve().parents[2].parent)
OUT = Path("datasets/fight_experiment/motion")
GROUPS = {
    "fights": "fights folder (not verified fights; motion-pattern sample)",
    "walking": "ordinary activity reference",
    "sitting": "ordinary activity reference",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    clips = []
    for folder in ["fights", "walking", "sitting"]:
        clips += sorted((ROOT / folder).glob("*.mp4"))
    for p in clips:
        rel = f"{p.parent.name}/{p.name}"
        r = mp.analyse_clip(p)
        r["relative_path"] = rel
        r["group"] = GROUPS[p.parent.name]
        mp.write_result(OUT / f"{p.parent.name}__{p.stem[:24].replace(' ', '_')}.json", r)
        summary.append({"relative_path": rel, "group": r["group"], "outcome": r["outcome"],
                        "windows": len(r["windows"]), "flagged": [(e["t_start_s"], e["t_end_s"]) for e in r["flagged"]],
                        "repeat": r["repeat"]["value"], "reason": r["reason"]})
        print(rel, "->", r["outcome"], "| windows", len(r["windows"]), "| flagged", len(r["flagged"]), flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("summary written:", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    sys.exit(main())
