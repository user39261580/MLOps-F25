from fastapi.testclient import TestClient
from a2 import app

client = TestClient(app)


# ============================================================================
# Success Cases
# ============================================================================


def test_predict_valid_input():
    """Test prediction with valid input data (first row from dataset)"""
    valid_input = {
        "CRIM": 0.00632,
        "ZN": 18.0,
        "INDUS": 2.31,
        "CHAS": 0,
        "NOX": 0.538,
        "RM": 6.575,
        "AGE": 65.2,
        "DIS": 4.09,
        "RAD": 1,
        "TAX": 296,
        "PTRATIO": 15.3,
        "B": 396.9,
        "LSTAT": 4.98
    }
    
    response = client.post("/predict", json=valid_input)
    
    # If model is loaded, should return 200, otherwise 503
    if response.status_code == 200:
        data = response.json()
        assert "prediction" in data
        assert isinstance(data["prediction"], (int, float))
        assert data["prediction"] > 0  # Housing prices should be positive
        
        # Check for metadata
        assert "metadata" in data
        assert "app_version" in data["metadata"]
        assert "model_version" in data["metadata"]
        assert "model_name" in data["metadata"]
        assert "prediction_datetime" in data["metadata"]
    else:
        assert response.status_code == 503


def test_predict_different_values():
    """Test prediction with different valid input values"""
    valid_input = {
        "CRIM": 0.02731,
        "ZN": 0.0,
        "INDUS": 7.07,
        "CHAS": 0,
        "NOX": 0.469,
        "RM": 6.421,
        "AGE": 78.9,
        "DIS": 4.9671,
        "RAD": 2,
        "TAX": 242,
        "PTRATIO": 17.8,
        "B": 396.9,
        "LSTAT": 9.14
    }
    
    response = client.post("/predict", json=valid_input)
    
    if response.status_code == 200:
        data = response.json()
        assert "prediction" in data
        assert isinstance(data["prediction"], (int, float))
    else:
        assert response.status_code == 503


def test_predict_boundary_values():
    """Test prediction with boundary values"""
    boundary_input = {
        "CRIM": 0.0,
        "ZN": 0.0,
        "INDUS": 0.0,
        "CHAS": 1,  # Test with CHAS = 1
        "NOX": 0.3,
        "RM": 5.0,
        "AGE": 0.0,
        "DIS": 1.0,
        "RAD": 1,
        "TAX": 100,
        "PTRATIO": 10.0,
        "B": 100.0,
        "LSTAT": 1.0
    }
    
    response = client.post("/predict", json=boundary_input)
    
    if response.status_code == 200:
        data = response.json()
        assert "prediction" in data
    else:
        assert response.status_code == 503


# ============================================================================
# Failure Cases
# ============================================================================

def test_predict_missing_field():
    """Test prediction fails when required field is missing"""
    incomplete_input = {
        "CRIM": 0.00632,
        "ZN": 18.0,
        "INDUS": 2.31,
        # Missing CHAS
        "NOX": 0.538,
        "RM": 6.575,
        "AGE": 65.2,
        "DIS": 4.09,
        "RAD": 1,
        "TAX": 296,
        "PTRATIO": 15.3,
        "B": 396.9,
        "LSTAT": 4.98
    }
    
    response = client.post("/predict", json=incomplete_input)
    assert response.status_code == 422  # Unprocessable Entity
    data = response.json()
    assert "detail" in data


def test_predict_wrong_data_type_string():
    """Test prediction fails when field has wrong data type (string instead of number)"""
    invalid_input = {
        "CRIM": "invalid",  # Should be float, not string
        "ZN": 18.0,
        "INDUS": 2.31,
        "CHAS": 0,
        "NOX": 0.538,
        "RM": 6.575,
        "AGE": 65.2,
        "DIS": 4.09,
        "RAD": 1,
        "TAX": 296,
        "PTRATIO": 15.3,
        "B": 396.9,
        "LSTAT": 4.98
    }
    
    response = client.post("/predict", json=invalid_input)
    assert response.status_code == 422  # Unprocessable Entity
    data = response.json()
    assert "detail" in data


def test_predict_wrong_integer_type():
    """Test prediction with float for integer fields (CHAS, RAD, TAX)"""
    # Note: This should still work due to type coercion in Pydantic
    input_with_floats = {
        "CRIM": 0.00632,
        "ZN": 18.0,
        "INDUS": 2.31,
        "CHAS": 0.0,  # Float but should be coerced to int
        "NOX": 0.538,
        "RM": 6.575,
        "AGE": 65.2,
        "DIS": 4.09,
        "RAD": 1.0,  # Float but should be coerced to int
        "TAX": 296.0,  # Float but should be coerced to int
        "PTRATIO": 15.3,
        "B": 396.9,
        "LSTAT": 4.98
    }
    
    response = client.post("/predict", json=input_with_floats)
    # This should work because Pydantic coerces compatible types
    # If model is loaded, should return 200, otherwise 503
    assert response.status_code in [200, 503]


def test_predict_extra_fields():
    """Test prediction with extra unexpected fields (should be ignored)"""
    input_with_extra = {
        "CRIM": 0.00632,
        "ZN": 18.0,
        "INDUS": 2.31,
        "CHAS": 0,
        "NOX": 0.538,
        "RM": 6.575,
        "AGE": 65.2,
        "DIS": 4.09,
        "RAD": 1,
        "TAX": 296,
        "PTRATIO": 15.3,
        "B": 396.9,
        "LSTAT": 4.98,
        "EXTRA_FIELD": 999  # Extra field
    }
    
    response = client.post("/predict", json=input_with_extra)
    # Extra fields are typically ignored by Pydantic
    # If model is loaded, should return 200, otherwise 503
    assert response.status_code in [200, 503]


def test_predict_negative_values():
    """Test prediction with negative values (edge case)"""
    negative_input = {
        "CRIM": -1.0,  # Negative crime rate (unusual but testing)
        "ZN": 18.0,
        "INDUS": 2.31,
        "CHAS": 0,
        "NOX": 0.538,
        "RM": 6.575,
        "AGE": 65.2,
        "DIS": 4.09,
        "RAD": 1,
        "TAX": 296,
        "PTRATIO": 15.3,
        "B": 396.9,
        "LSTAT": 4.98
    }
    
    response = client.post("/predict", json=negative_input)
    # Model might accept this, but it's unusual data
    # If model is loaded, should return 200, otherwise 503
    assert response.status_code in [200, 503, 500]


def test_predict_null_values():
    """Test prediction fails when field is null"""
    null_input = {
        "CRIM": 0.00632,
        "ZN": 18.0,
        "INDUS": 2.31,
        "CHAS": None,  # Null value
        "NOX": 0.538,
        "RM": 6.575,
        "AGE": 65.2,
        "DIS": 4.09,
        "RAD": 1,
        "TAX": 296,
        "PTRATIO": 15.3,
        "B": 396.9,
        "LSTAT": 4.98
    }
    
    response = client.post("/predict", json=null_input)
    assert response.status_code == 422  # Unprocessable Entity
    data = response.json()
    assert "detail" in data


def test_predict_empty_request():
    """Test prediction fails with empty request body"""
    response = client.post("/predict", json={})
    assert response.status_code == 422  # Unprocessable Entity
    data = response.json()
    assert "detail" in data


# ============================================================================
# Model Version Parameter Tests
# ============================================================================

def test_predict_with_specific_model_version():
    """Test prediction with a specific model version parameter"""
    valid_input = {
        "CRIM": 0.00632,
        "ZN": 18.0,
        "INDUS": 2.31,
        "CHAS": 0,
        "NOX": 0.538,
        "RM": 6.575,
        "AGE": 65.2,
        "DIS": 4.09,
        "RAD": 1,
        "TAX": 296,
        "PTRATIO": 15.3,
        "B": 396.9,
        "LSTAT": 4.98
    }
    
    # Test with model_version=1
    response = client.post("/predict?model_version=1", json=valid_input)
    
    if response.status_code == 200:
        data = response.json()
        assert "prediction" in data
        assert "metadata" in data
        assert data["metadata"]["model_version"] == 1
    else:
        # Model version might not exist
        assert response.status_code in [503, 500]


def test_predict_with_invalid_model_version():
    """Test prediction with non-existent model version"""
    valid_input = {
        "CRIM": 0.00632,
        "ZN": 18.0,
        "INDUS": 2.31,
        "CHAS": 0,
        "NOX": 0.538,
        "RM": 6.575,
        "AGE": 65.2,
        "DIS": 4.09,
        "RAD": 1,
        "TAX": 296,
        "PTRATIO": 15.3,
        "B": 396.9,
        "LSTAT": 4.98
    }
    
    # Test with a very high version number that likely doesn't exist
    response = client.post("/predict?model_version=0", json=valid_input)
    
    # Should return 503 or 500 for non-existent version
    assert response.status_code in [503, 500]

# ============================================================================
# Run tests with pytest
# ============================================================================
# To run these tests, execute:
#   pytest test_a2.py
# 
# To run with verbose output:
#   pytest test_a2.py -v
#
# To run a specific test:
#   pytest test_a2.py::test_predict_valid_input -v
