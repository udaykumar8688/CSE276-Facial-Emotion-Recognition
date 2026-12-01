import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_utils import (
    CLASS_NAMES,
    annotate_face_box,
    compute_dataset_summary,
    detect_faces_rgb,
    load_fer2013,
    preprocess_grayscale_face,
    split_dataset,
)
from src.model import build_model


class PipelineTests(unittest.TestCase):
    def test_class_names(self):
        self.assertEqual(
            CLASS_NAMES,
            ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
        )

    def test_split_dataset(self):
        x = np.zeros((6, 48, 48, 1), dtype=np.float32)
        y = np.array([0, 1, 2, 3, 4, 5])
        splits = np.array(
            [
                "Training",
                "Training",
                "PublicTest",
                "PublicTest",
                "PrivateTest",
                "PrivateTest",
            ]
        )
        parts = split_dataset(x, y, splits)
        self.assertEqual(len(parts["train"][0]), 2)
        self.assertEqual(len(parts["val"][0]), 2)
        self.assertEqual(len(parts["test"][0]), 2)

    def test_split_dataset_missing_split_raises(self):
        x = np.zeros((2, 48, 48, 1), dtype=np.float32)
        y = np.array([0, 1])
        splits = np.array(["Training", "PublicTest"])
        with self.assertRaises(ValueError):
            split_dataset(x, y, splits)

    def test_load_fer2013_roundtrip_and_summary(self):
        pixel_str = " ".join(["128"] * (48 * 48))
        df = pd.DataFrame(
            [
                {"emotion": 0, "pixels": pixel_str, "Usage": "Training"},
                {"emotion": 3, "pixels": pixel_str, "Usage": "PublicTest"},
                {"emotion": 6, "pixels": pixel_str, "Usage": "PrivateTest"},
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "fer2013.csv"
            df.to_csv(csv_path, index=False)
            images, labels, splits = load_fer2013(csv_path)

        self.assertEqual(images.shape, (3, 48, 48, 1))
        self.assertAlmostEqual(float(images.mean()), 128.0 / 255.0, places=5)
        self.assertEqual(labels.tolist(), [0, 3, 6])
        self.assertEqual(splits.tolist(), ["Training", "PublicTest", "PrivateTest"])

        summary = compute_dataset_summary(labels, splits)
        self.assertEqual(summary["total_samples"], 3)
        self.assertEqual(summary["splits"]["Training"], 1)
        self.assertEqual(summary["overall_class_counts"]["happy"], 1)

    def test_load_fer2013_invalid_pixel_count_raises(self):
        df = pd.DataFrame(
            [{"emotion": 0, "pixels": "10 20 30", "Usage": "Training"}]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "bad.csv"
            df.to_csv(csv_path, index=False)
            with self.assertRaises(ValueError):
                load_fer2013(csv_path)

    def test_preprocess_grayscale_face(self):
        crop = np.full((96, 96), 255, dtype=np.uint8)
        tensor = preprocess_grayscale_face(crop)
        self.assertEqual(tensor.shape, (1, 48, 48, 1))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(float(tensor.max()), 1.0, places=5)

    def test_annotate_face_box_preserves_shape(self):
        img = np.zeros((120, 120, 3), dtype=np.uint8)
        annotated = annotate_face_box(img, (20, 20, 60, 60), "Happy (91.2%)")
        self.assertEqual(annotated.shape, img.shape)
        self.assertFalse(np.array_equal(annotated, img))

    def test_detect_faces_rgb_loads_cascade(self):
        img = np.zeros((120, 120, 3), dtype=np.uint8)
        boxes, gray = detect_faces_rgb(img)
        self.assertEqual(boxes, [])
        self.assertEqual(gray.shape, (120, 120))

    def test_model_output_shape_and_forward_pass(self):
        model = build_model()
        self.assertEqual(model.output_shape, (None, 7))
        batch = np.zeros((2, 48, 48, 1), dtype=np.float32)
        preds = model.predict(batch, verbose=0)
        self.assertEqual(preds.shape, (2, 7))
        np.testing.assert_allclose(preds.sum(axis=1), np.ones(2), atol=1e-5)

    def test_model_with_augmentation_builds(self):
        model = build_model(use_augmentation=True)
        self.assertEqual(model.output_shape, (None, 7))


if __name__ == "__main__":
    unittest.main()
