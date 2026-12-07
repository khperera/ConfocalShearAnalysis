"""Regression coverage for explicit/default 2D and 3D configuration selection."""
import unittest
from unittest.mock import Mock, patch
from src.core.collection import ImageCollection


class ConfigurationSelectionTests(unittest.TestCase):
    def make_collection(self):
        instance = ImageCollection.__new__(ImageCollection)
        instance.config_file_path = "experiment.json"
        instance.image_storage = {0: Mock()}
        instance.holder_3d = Mock()
        return instance

    def test_2d_default_and_override(self):
        for supplied, expected in [(None, "experiment.json"), ("segmentation.json", "segmentation.json")]:
            with self.subTest(supplied=supplied), patch("src.core.collection.segmentor.ImageSegment") as factory:
                instance = self.make_collection()
                instance.apply_segmentation(supplied)
                factory.assert_called_once_with(config_file_path=expected)
                factory.return_value.apply_segmentation.assert_called_once_with(instance.image_storage[0])

    def test_3d_default_and_override(self):
        for supplied, expected in [(None, "experiment.json"), ("segmentation.json", "segmentation.json")]:
            with self.subTest(supplied=supplied), patch("src.core.collection.segmentor_3d.ImageSegment") as factory:
                instance = self.make_collection()
                instance.segment_3d_image(supplied)
                factory.assert_called_once_with(config_file_path=expected)
                factory.return_value.apply_segmentation.assert_called_once_with(instance.holder_3d)
                factory.return_value.save_cuts.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
