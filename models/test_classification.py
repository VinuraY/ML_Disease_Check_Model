import torch
import pytest
from unittest.mock import patch
from models.classification import PerLeafDiagnoser, TARGET_CLASSES

@pytest.fixture
def diagnoser():
    # We can mock timm.create_model to avoid actually loading the weights during test setup
    with patch('models.classification.timm.create_model') as mock_create_model:
        # Mocking the backbone output shape for dummy input calculation
        mock_backbone = mock_create_model.return_value
        mock_backbone.return_value = torch.randn(1, 768) # mock in_features

        model = PerLeafDiagnoser(pretrained=False)
        return model

def test_predict_thresholding_and_ood(diagnoser):
    # Set known ood threshold
    diagnoser.ood_energy_threshold = -15.0

    # We want to test predict, which calls forward. We mock forward to return fixed logits.
    # We have 14 TARGET_CLASSES.
    # Energy = -logsumexp(logits)
    # Logsumexp calculation:

    # Let's craft an ID sample with energy = -20.
    # We need logsumexp to be 20. Max logit = 20.
    logits_id = torch.full((1, len(TARGET_CLASSES)), -30.0)
    logits_id[0, 0] = 20.0 # High confidence for class 0
    logits_id[0, 1] = 18.0 # High confidence for class 1

    # Let's craft an OOD sample with energy > -15.
    logits_ood = torch.full((1, len(TARGET_CLASSES)), 0.0)

    logits = torch.cat([logits_id, logits_ood], dim=0)

    with patch.object(diagnoser, 'forward', return_value=(logits, None)):
        batch_results = diagnoser.predict(torch.randn(2, 3, 224, 224), class_thresholds=0.5)

        # Check Batch 0 (ID)
        res_id = batch_results[0]
        assert not res_id['is_unknown']
        assert res_id['energy_score'] < -15.0

        # Logit 20 -> sigmoid ~1.0. Logit 18 -> sigmoid ~1.0. Logit -30 -> sigmoid ~0.0.
        assert len(res_id['conditions']) == 2
        assert res_id['conditions'][0]['condition'] == TARGET_CLASSES[0]
        assert res_id['conditions'][1]['condition'] == TARGET_CLASSES[1]

        # Check confidence (both will round to 1.0 due to float32 limits if we check strictly,
        # but 20 vs 18 might show a small difference if not 1.0 exactly.
        # Sigmoid(20) = 0.9999999979, Sigmoid(18) = 0.9999999849.
        # Actually torch might output 1.0 for both. We just check order or relax the strictly greater check.)
        assert res_id['conditions'][0]['confidence'] >= res_id['conditions'][1]['confidence']

        # Check Batch 1 (OOD)
        res_ood = batch_results[1]
        assert res_ood['is_unknown']
        assert res_ood['energy_score'] > -15.0

        # Logit 0 -> sigmoid 0.5. Threshold is 0.5, so all classes might be included if >= 0.5.
        assert len(res_ood['conditions']) == len(TARGET_CLASSES)

def test_predict_custom_class_thresholds(diagnoser):
    diagnoser.ood_energy_threshold = -15.0

    logits = torch.full((1, len(TARGET_CLASSES)), -10.0)
    # class 0: logit 0.0 -> prob 0.5
    # class 1: logit 1.0 -> prob ~0.73
    # class 2: logit 2.0 -> prob ~0.88
    logits[0, 0] = 0.0
    logits[0, 1] = 1.0
    logits[0, 2] = 2.0

    with patch.object(diagnoser, 'forward', return_value=(logits, None)):
        # Default is 0.5. Class 0 requires 0.6 (won't pass). Class 1 requires 0.8 (won't pass).
        # Class 2 requires 0.8 (will pass).
        custom_thresh = {
            TARGET_CLASSES[0]: 0.6,
            TARGET_CLASSES[1]: 0.8,
            TARGET_CLASSES[2]: 0.8
        }

        batch_results = diagnoser.predict(torch.randn(1, 3, 224, 224), class_thresholds=custom_thresh)

        conditions = batch_results[0]['conditions']
        assert len(conditions) == 1
        assert conditions[0]['condition'] == TARGET_CLASSES[2]
