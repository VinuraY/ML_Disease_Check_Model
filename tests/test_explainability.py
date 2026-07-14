import sys
import pytest
import importlib

def test_explainer_initialization_missing_gradcam(monkeypatch):
    """
    Test that Explainer raises an ImportError when pytorch_grad_cam is missing.
    """
    # Mock pytorch_grad_cam to be missing
    monkeypatch.setitem(sys.modules, 'pytorch_grad_cam', None)

    # Reload the module to reflect the missing dependency
    import utils.explainability
    importlib.reload(utils.explainability)

    # Assert that Explainer raises an ImportError on initialization
    with pytest.raises(ImportError, match=r"Please install grad-cam to use Explainer \(pip install grad-cam\)"):
        utils.explainability.Explainer(None, None)

    # Clean up by reloading the module with the correct environment
    monkeypatch.delitem(sys.modules, 'pytorch_grad_cam', raising=False)
    importlib.reload(utils.explainability)
