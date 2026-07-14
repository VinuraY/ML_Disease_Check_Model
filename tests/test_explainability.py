import pytest
from unittest.mock import patch
import utils.explainability as explainability

def test_explainer_initialization_missing_grad_cam():
    """
    Test that Explainer raises an ImportError if GradCAM is not installed.
    """
    # Temporarily set GradCAM to None to simulate the ImportError during import
    with patch('utils.explainability.GradCAM', None):
        with pytest.raises(ImportError, match=r"Please install grad-cam to use Explainer \(pip install grad-cam\)"):
            explainability.Explainer(model=None, target_layer=None)
