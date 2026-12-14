"""Isolated, bounded CPU analysis for one job."""
import sys
from pathlib import Path

from .media import read_json
from .motion import analyze_motion
from .progress import Progress


def analyze(root, source):
    models = read_json(root / "request.json")["motion_models"]
    cuts = read_json(root / "scene/draft-context.json")["candidates"]
    count = len(read_json(root / "intake/timeline.json")["pts"])
    progress = Progress(root)

    def update(number):
        if number == count or number % 5 == 1:
            progress("motion_analysis", number, count)

    report = analyze_motion(source, root / "motion", models=Path(models), cuts=cuts, progress=update)
    print(report["status"], report["frame_count"], report.get("reason", ""), flush=True)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), Path(sys.argv[2]))
