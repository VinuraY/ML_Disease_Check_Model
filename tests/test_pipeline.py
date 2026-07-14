import numpy as np
from unittest.mock import patch
from pipeline.main import LettucePipeline

@patch('pipeline.main.LeafSegmenter')
@patch('pipeline.main.PerLeafDiagnoser')
def test_preprocess_image(mock_diagnoser, mock_segmenter):
    # Mocking to avoid loading heavy models during tests
    pipeline = LettucePipeline(device='cpu')

    # Create a dummy image (gradient, shape 100x100x3, uint8)
    dummy_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    for i in range(100):
        dummy_bgr[i, :, 0] = i * 2
        dummy_bgr[:, i, 1] = i * 2
        dummy_bgr[i, i, 2] = 255

    rgb_img = pipeline._preprocess_image(dummy_bgr)

    # Output shape should match input shape
    assert rgb_img.shape == (100, 100, 3)

    # Datatype should be uint8
    assert rgb_img.dtype == np.uint8

    # Values should be within 0-255
    assert np.all(rgb_img >= 0) and np.all(rgb_img <= 255)
