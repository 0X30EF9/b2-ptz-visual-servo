#!/usr/bin/env python3
"""Launch the generic ROS2 topic-driven PTZ visual servo node."""

from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

from ptz_visual_servo.ros_node import GenericPtzVisualServoNode

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run generic ROS2 topic-driven PTZ visual servo node.")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "config" / "ros_generic.json"))
    ap.add_argument("--registry", default=str(PROJECT_ROOT / "captures" / "point_registry.json"))
    ap.add_argument("--save-dir", default=str(PROJECT_ROOT / "captures" / "ros_node"))
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    node = GenericPtzVisualServoNode(
        cfg,
        registry_path=Path(args.registry) if args.registry else None,
        save_dir=Path(args.save_dir) if args.save_dir else None,
    )

    stop = False

    def _handle_sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        while not stop:
            time.sleep(0.2)
    finally:
        node.close()


if __name__ == "__main__":
    main()
