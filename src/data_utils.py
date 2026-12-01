from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

CLASS_NAMES: List[str] = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]

SPLIT_ALIASES: Dict[str, str] = {
    "train": "Training",
    "training": "Training",
    "publictest": "PublicTest",
    "public_test": "PublicTest",
    "privatetest": "PrivateTest",
    "private_test": "PrivateTest",
}

CASCADE_PATH: str = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def load_fer2013(csv_path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and validate a FER-2013 CSV file into normalized images, labels, and splits."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download FER-2013 and place fer2013.csv in data/."
        )
    df = pd.read_csv(path)
    required = {"emotion", "pixels", "Usage"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    def parse_pixels(value):
        arr = np.fromstring(str(value), sep=" ", dtype=np.float32)
        if arr.size != 48 * 48:
            raise ValueError(f"Expected 2304 pixel values, received {arr.size}.")
        return arr.reshape(48, 48, 1)

    images = np.stack([parse_pixels(v) for v in df["pixels"]]).astype("float32") / 255.0
    labels = df["emotion"].astype("int64").to_numpy()
    if np.any((labels < 0) | (labels >= len(CLASS_NAMES))):
        raise ValueError("Emotion labels must be integers from 0 to 6.")
    split = df["Usage"].astype(str).str.strip().str.lower().map(SPLIT_ALIASES)
    if split.isna().any():
        bad = sorted(df.loc[split.isna(), "Usage"].astype(str).unique())
        raise ValueError(f"Unrecognized Usage split value(s): {bad}")
    return images, labels, split.to_numpy()


def split_dataset(
    images: np.ndarray, labels: np.ndarray, splits: np.ndarray
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Partition dataset arrays into Training, PublicTest, and PrivateTest subsets."""
    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for key, canonical in [
        ("train", "Training"),
        ("val", "PublicTest"),
        ("test", "PrivateTest"),
    ]:
        mask = splits == canonical
        if not mask.any():
            raise ValueError(f"No rows found for the {canonical} split.")
        result[key] = (images[mask], labels[mask])
    return result


def compute_dataset_summary(labels: np.ndarray, splits: np.ndarray) -> Dict[str, object]:
    """Compute per-split and per-class sample counts for reporting and EDA."""
    split_counts: Dict[str, Dict[str, int]] = {}
    for canonical in ("Training", "PublicTest", "PrivateTest"):
        mask = splits == canonical
        counts = np.bincount(labels[mask], minlength=len(CLASS_NAMES)) if mask.any() else np.zeros(len(CLASS_NAMES), dtype=int)
        split_counts[canonical] = {
            CLASS_NAMES[idx]: int(counts[idx]) for idx in range(len(CLASS_NAMES))
        }

    total_counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    return {
        "total_samples": int(len(labels)),
        "splits": {
            name: int(sum(class_map.values())) for name, class_map in split_counts.items()
        },
        "per_split_class_counts": split_counts,
        "overall_class_counts": {
            CLASS_NAMES[idx]: int(total_counts[idx]) for idx in range(len(CLASS_NAMES))
        },
    }


def preprocess_grayscale_face(gray_face: np.ndarray) -> np.ndarray:
    """Resize a 2D grayscale face crop to (1, 48, 48, 1) normalized to [0, 1]."""
    if gray_face.ndim != 2:
        raise ValueError("Expected a 2D grayscale image.")
    if gray_face.size == 0:
        raise ValueError("Face crop is empty.")
    resized = cv2.resize(gray_face, (48, 48), interpolation=cv2.INTER_AREA)
    return resized.astype("float32").reshape(1, 48, 48, 1) / 255.0


def detect_faces_rgb(
    rgb_image: np.ndarray,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: Tuple[int, int] = (40, 40),
    cascade_path: Optional[str] = None,
) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    """Detect frontal faces in an RGB image, sorted largest-first, and return grayscale image."""
    frame = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detector = cv2.CascadeClassifier(cascade_path or CASCADE_PATH)
    if detector.empty():
        raise RuntimeError("Failed to load OpenCV Haar cascade classifier.")
    raw_faces = detector.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )
    boxes = [tuple(int(v) for v in box) for box in raw_faces]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes, gray


def annotate_face_box(
    rgb_image: np.ndarray,
    box: Tuple[int, int, int, int],
    label_text: str,
) -> np.ndarray:
    """Draw a bounding box and expression label onto a copy of an RGB image."""
    annotated = rgb_image.copy()
    x, y, w, h = box
    color = (56, 189, 248)
    cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, min(1.0, w / 220.0))
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label_text, font, scale, thickness)
    top = max(0, y - text_h - baseline - 8)
    cv2.rectangle(annotated, (x, top), (x + text_w + 10, top + text_h + baseline + 8), color, -1)
    cv2.putText(
        annotated,
        label_text,
        (x + 5, top + text_h + 4),
        font,
        scale,
        (15, 23, 42),
        thickness,
        cv2.LINE_AA,
    )
    return annotated
