"""Start the surveillance dashboard:  python -m app  [--host 127.0.0.1] [--port 8000]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    from src.utils import load_config, PROJECT_ROOT
    cfg = load_config(PROJECT_ROOT / "configs" / "app.yaml")["server"]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=cfg["host"])
    ap.add_argument("--port", type=int, default=cfg["port"])
    a = ap.parse_args()
    import uvicorn
    print(f"\n  Human Anomaly Detection dashboard:  http://{a.host}:{a.port}\n")
    uvicorn.run("app.server:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
