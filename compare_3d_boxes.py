"""Compare camera-frame RGB-D reference boxes with radar 3D boxes."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from bbox3d.comparison import (
    ClassMode,
    assign_maximum_iou,
    calculate_map,
    validate_shared_frame_indices,
)
from bbox3d.comparison_io import load_boxes, write_comparison_outputs
from bbox3d.errors import BBox3DError


LOGGER = logging.getLogger(__name__)


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for a 3D-box comparison run."""
    parser = argparse.ArgumentParser(
        description=(
            "Calculate oriented 3D IoU and mAP for radar boxes already expressed "
            "in the RealSense color-camera coordinate frame."
        )
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="RGB-D reference .json/.jsonl file or directory.",
    )
    parser.add_argument(
        "--radar",
        type=Path,
        required=True,
        help="Radar .json/.jsonl file or directory containing camera-frame boxes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for comparison_summary.json, iou_report.csv, and matches.jsonl.",
    )
    parser.add_argument(
        "--iou-thresholds",
        type=float,
        nargs="+",
        default=(0.25, 0.50),
        metavar="VALUE",
        help="One or more AP IoU thresholds in (0, 1]. Defaults to 0.25 0.50.",
    )
    parser.add_argument(
        "--class-mode",
        choices=("agnostic", "strict"),
        default="agnostic",
        help=(
            "Use all vehicle boxes together, or require equal vehicle_class labels. "
            "Defaults to agnostic because radar records may use vehicle_class=unknown."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed loading information.",
    )
    return parser


def configure_logging(verbose: bool) -> None:
    """Configure command-line logging verbosity."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def run_comparison(
    reference_path: Path,
    radar_path: Path,
    output_directory: Path,
    iou_thresholds: Sequence[float],
    class_mode: ClassMode,
) -> None:
    """Load boxes, calculate metrics, and persist comparison artifacts."""
    reference_load = load_boxes(reference_path, "reference")
    radar_load = load_boxes(radar_path, "radar")
    validate_shared_frame_indices(reference_load.boxes, radar_load.boxes)
    assignment = assign_maximum_iou(
        reference_load.boxes,
        radar_load.boxes,
        class_mode,
    )
    map_result = calculate_map(
        reference_load.boxes,
        radar_load.boxes,
        iou_thresholds,
        class_mode,
    )
    write_comparison_outputs(
        output_directory,
        assignment,
        map_result,
        reference_load,
        radar_load,
        class_mode,
        iou_thresholds,
    )
    LOGGER.info(
        "Comparison complete: %d matched pairs, %d unmatched reference boxes, %d unmatched radar boxes.",
        len(assignment.matches),
        len(assignment.unmatched_references),
        len(assignment.unmatched_predictions),
    )
    if map_result.available:
        LOGGER.info("Class-%s mAP: %.6f", class_mode, map_result.mean_average_precision)
        return
    LOGGER.warning("mAP unavailable: %s", map_result.unavailable_reason)


def main() -> int:
    """Execute the command-line entry point."""
    parser = build_argument_parser()
    arguments = parser.parse_args()
    configure_logging(arguments.verbose)
    try:
        run_comparison(
            arguments.reference,
            arguments.radar,
            arguments.output,
            arguments.iou_thresholds,
            arguments.class_mode,
        )
    except BBox3DError as error:
        LOGGER.error("Comparison failed: %s", error)
        return 2
    except OSError as error:
        LOGGER.error("Comparison failed while writing output: %s", error)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
