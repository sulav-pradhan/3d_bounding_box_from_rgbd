"""YOLO vehicle-segmentation adapter."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from bbox3d.errors import BBox3DError, OptionalDependencyError
from bbox3d.models import VehicleDetection


class VehicleSegmenter:
    """Load a YOLO model and return only allowed vehicle detections."""

    def __init__(
        self,
        model_path: Path,
        class_allowlist: tuple[str, ...],
        confidence_threshold: float,
    ) -> None:
        requested_model = str(model_path).strip()
        candidate_path = Path(requested_model).expanduser()
        if candidate_path.is_file():
            self.model_path: Path | None = candidate_path.resolve()
            model_argument = str(self.model_path)
        elif (
            candidate_path.name == requested_model
            and candidate_path.suffix.lower() == ".pt"
        ):
            self.model_path = None
            model_argument = requested_model
        else:
            raise BBox3DError(
                f"Model checkpoint path does not exist: '{candidate_path}'. "
                "Pass an existing local checkpoint path or a bare Ultralytics "
                "checkpoint name such as 'yolo26n-seg.pt'."
            )
        self.class_allowlist = frozenset(name.lower() for name in class_allowlist)
        self.confidence_threshold = confidence_threshold
        try:
            import ultralytics
            from ultralytics import YOLO
        except ImportError as error:
            raise OptionalDependencyError(
                "Ultralytics is required for model inference; install "
                "requirements-bbox3d.txt"
            ) from error
        try:
            self._model = YOLO(model_argument)
        except Exception as error:
            raise BBox3DError(
                f"Unable to load vehicle model '{model_argument}': {error}"
            ) from error
        self._ultralytics_version = getattr(ultralytics, "__version__", "unknown")
        resolved_weight_path = _resolve_loaded_weight_path(self._model, self.model_path)
        self.model_metadata = {
            "requested": model_argument,
            "path": str(resolved_weight_path) if resolved_weight_path is not None else model_argument,
            "sha256": _file_sha256(resolved_weight_path) if resolved_weight_path is not None else None,
            "ultralytics_version": self._ultralytics_version,
        }

    def predict(self, rgb_bgr: np.ndarray) -> tuple[VehicleDetection, ...]:
        """Run inference and return accepted masks at source-image resolution."""
        if rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
            raise BBox3DError("Inference expects a three-channel BGR image")
        try:
            predictions = self._model.predict(
                source=rgb_bgr,
                conf=self.confidence_threshold,
                retina_masks=True,
                verbose=False,
            )
        except Exception as error:
            raise BBox3DError(f"YOLO inference failed: {error}") from error
        if not predictions:
            return ()

        result = predictions[0]
        if result.boxes is None or len(result.boxes) == 0:
            return ()
        names = result.names
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        confidences = result.boxes.conf.detach().cpu().numpy().astype(float)
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        mask_data = None
        if result.masks is not None and result.masks.data is not None:
            mask_data = result.masks.data.detach().cpu().numpy()

        image_height, image_width = rgb_bgr.shape[:2]
        accepted: list[VehicleDetection] = []
        for prediction_index, (class_id, confidence, raw_box) in enumerate(
            zip(classes, confidences, boxes, strict=True)
        ):
            if not np.isfinite(confidence) or not np.all(np.isfinite(raw_box)):
                continue
            vehicle_class = _class_name(names, int(class_id))
            if vehicle_class not in self.class_allowlist:
                continue
            if float(confidence) < self.confidence_threshold:
                continue
            bbox = _clip_box(raw_box, image_width, image_height)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            instance_mask = None
            mask_source = "bounding_box_depth_fallback"
            if mask_data is not None and prediction_index < len(mask_data):
                raw_mask = mask_data[prediction_index]
                if raw_mask.shape == (image_height, image_width):
                    instance_mask = raw_mask > 0.5
                else:
                    instance_mask = _resize_mask(
                        raw_mask,
                        prediction_index,
                        image_width,
                        image_height,
                    )
                instance_mask = _clip_mask_to_box(instance_mask, bbox)
                mask_source = "instance_segmentation"
            accepted.append(
                VehicleDetection(
                    detection_id=len(accepted),
                    vehicle_class=vehicle_class,
                    confidence=float(confidence),
                    bbox_xyxy=bbox,
                    mask=instance_mask,
                    mask_source=mask_source,
                )
            )
        return tuple(accepted)


def _resize_mask(
    raw_mask: np.ndarray,
    prediction_index: int,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Resize a non-native model mask as a compatibility fallback."""
    try:
        import cv2
    except ImportError as error:
        raise OptionalDependencyError(
            "OpenCV is required to resize predicted masks; install "
            "requirements-bbox3d.txt"
        ) from error
    try:
        resized_mask = cv2.resize(
            raw_mask.astype(np.float32),
            (image_width, image_height),
            interpolation=cv2.INTER_NEAREST,
        )
    except Exception as error:
        raise BBox3DError(
            f"Unable to resize instance mask {prediction_index} to "
            f"{image_width}x{image_height}: {error}"
        ) from error
    return resized_mask > 0.5


def _clip_mask_to_box(
    instance_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    """Remove mask pixels outside the native-coordinate detector box."""
    x1, y1, x2, y2 = bbox
    clipped_mask = np.zeros(instance_mask.shape, dtype=bool)
    clipped_mask[y1:y2, x1:x2] = True
    return instance_mask & clipped_mask


def _class_name(names: Any, class_id: int) -> str:
    try:
        name = names[class_id]
    except (KeyError, IndexError, TypeError) as error:
        raise BBox3DError(f"Model returned unknown class id {class_id}") from error
    return str(name).strip().lower()


def _clip_box(
    box: np.ndarray,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (float(value) for value in box)
    return (
        max(0, int(np.floor(x1))),
        max(0, int(np.floor(y1))),
        min(image_width, int(np.ceil(x2))),
        min(image_height, int(np.ceil(y2))),
    )


def _file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_loaded_weight_path(model: Any, local_path: Path | None) -> Path | None:
    """Find the checkpoint path reported by Ultralytics after model loading."""
    if local_path is not None:
        return local_path
    candidate_paths = (
        getattr(model, "ckpt_path", None),
        getattr(getattr(model, "model", None), "pt_path", None),
    )
    for candidate in candidate_paths:
        if not candidate:
            continue
        candidate_path = Path(candidate).expanduser()
        if candidate_path.is_file():
            return candidate_path.resolve()
    return None
