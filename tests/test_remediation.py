import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.remediation import get_remediation

def test_get_remediation_known_condition():
    # Test a known condition
    result = get_remediation("Healthy")
    assert result["action"] == "No action needed."
    assert "sensor_checks" in result
    assert len(result["sensor_checks"]) == 1
    assert "Maintain current optimal parameters" in result["sensor_checks"][0]

    result2 = get_remediation("Nitrogen Deficiency")
    assert result2["action"] == "Check/raise N ppm toward 100-150 ppm range."
    assert "Verify EC within 1.2-1.8 mS/cm." in result2["sensor_checks"]

def test_get_remediation_unknown_condition():
    # Test an unknown condition
    result = get_remediation("Unknown Condition")
    assert result["action"] == "No specific remediation defined."
    assert result["sensor_checks"] == []

def run_tests():
    test_get_remediation_known_condition()
    test_get_remediation_unknown_condition()
    print("All remediation tests passed!")

if __name__ == "__main__":
    run_tests()
