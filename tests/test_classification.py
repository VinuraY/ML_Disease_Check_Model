import torch
import pytest
from models.classification import MultiLabelFocalLoss

def test_multilabel_focal_loss_init():
    loss_fn = MultiLabelFocalLoss(alpha=0.5, gamma=1.0, reduction='sum')
    assert loss_fn.alpha == 0.5
    assert loss_fn.gamma == 1.0
    assert loss_fn.reduction == 'sum'

def test_multilabel_focal_loss_forward_shape_none():
    loss_fn = MultiLabelFocalLoss(reduction='none')
    inputs = torch.randn(4, 10)
    targets = torch.randint(0, 2, (4, 10)).float()
    out = loss_fn(inputs, targets)
    assert out.shape == (4, 10)

def test_multilabel_focal_loss_forward_shape_mean():
    loss_fn = MultiLabelFocalLoss(reduction='mean')
    inputs = torch.randn(4, 10)
    targets = torch.randint(0, 2, (4, 10)).float()
    out = loss_fn(inputs, targets)
    assert out.dim() == 0

def test_multilabel_focal_loss_forward_shape_sum():
    loss_fn = MultiLabelFocalLoss(reduction='sum')
    inputs = torch.randn(4, 10)
    targets = torch.randint(0, 2, (4, 10)).float()
    out = loss_fn(inputs, targets)
    assert out.dim() == 0

def test_multilabel_focal_loss_value():
    alpha = 0.25
    gamma = 2.0
    loss_fn = MultiLabelFocalLoss(alpha=alpha, gamma=gamma, reduction='none')

    inputs = torch.tensor([[1.0, -1.0], [0.0, 2.0]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    bce = torch.nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    pt = torch.exp(-bce)
    expected_focal = alpha * (1 - pt) ** gamma * bce

    out = loss_fn(inputs, targets)
    assert torch.allclose(out, expected_focal)

    loss_mean = MultiLabelFocalLoss(alpha=alpha, gamma=gamma, reduction='mean')
    out_mean = loss_mean(inputs, targets)
    assert torch.allclose(out_mean, expected_focal.mean())

    loss_sum = MultiLabelFocalLoss(alpha=alpha, gamma=gamma, reduction='sum')
    out_sum = loss_sum(inputs, targets)
    assert torch.allclose(out_sum, expected_focal.sum())

def test_multilabel_focal_loss_extreme_values():
    """Test with extreme logit values to check numerical stability."""
    loss_fn = MultiLabelFocalLoss(reduction='none')
    inputs = torch.tensor([[100.0, -100.0]])
    targets = torch.tensor([[1.0, 0.0]])

    out = loss_fn(inputs, targets)
    # The BCE loss for these confident and correct predictions is very close to 0
    # The focal loss should also be 0
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-5)
