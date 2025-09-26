"""
Unit tests for preprocessor module.

This module contains comprehensive tests for the DataPreprocessor class and related functionality.
Tests cover data preprocessing, feature engineering, encoding, scaling, and error handling.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Import the module to test
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from preprocessor import DataPreprocessor, preprocess_churn_data


class TestDataPreprocessor:
    """Test cases for DataPreprocessor class."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create sample churn data
        self.sample_data = pd.DataFrame({
            'RowNumber': [1, 2, 3, 4, 5],
            'CustomerId': [101, 102, 103, 104, 105],
            'Surname': ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones'],
            'CreditScore': [619, 608, 502, 699, 850],
            'Geography': ['France', 'Spain', 'France', 'Germany', 'Spain'],
            'Gender': ['Female', 'Male', 'Female', 'Male', 'Female'],
            'Age': [42, 41, 42, 39, 43],
            'Tenure': [2, 1, 8, 1, 2],
            'Balance': [0.00, 83807.86, 159660.80, 0.00, 125510.82],
            'NumOfProducts': [1, 1, 3, 2, 1],
            'HasCrCard': [1, 0, 1, 0, 1],
            'IsActiveMember': [1, 1, 0, 0, 1],
            'EstimatedSalary': [101348.88, 112542.58, 113931.57, 93826.63, 79084.10],
            'Exited': [1, 0, 1, 0, 0]
        })

        # Create minimal valid data
        self.minimal_data = pd.DataFrame({
            'Geography': ['France', 'Spain'],
            'Gender': ['Female', 'Male'],
            'CreditScore': [600, 700],
            'Age': [30, 40],
            'Tenure': [1, 2],
            'Balance': [1000, 2000],
            'NumOfProducts': [1, 2],
            'EstimatedSalary': [50000, 60000],
            'Exited': [0, 1]
        })

    def test_init_default_parameters(self):
        """Test DataPreprocessor initialization with default parameters."""
        preprocessor = DataPreprocessor()

        assert preprocessor.columns_to_drop == ['RowNumber', 'CustomerId', 'Surname']
        assert preprocessor.categorical_columns == ['Geography', 'Gender']
        assert preprocessor.numerical_columns == ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
        assert preprocessor.target_column == 'Exited'
        assert preprocessor.test_size == 0.2
        assert preprocessor.random_state == 42
        assert not preprocessor.is_fitted

    def test_init_custom_parameters(self):
        """Test DataPreprocessor initialization with custom parameters."""
        custom_columns_to_drop = ['col1', 'col2']
        custom_categorical = ['cat1', 'cat2']
        custom_numerical = ['num1', 'num2']
        custom_target = 'target'

        preprocessor = DataPreprocessor(
            columns_to_drop=custom_columns_to_drop,
            categorical_columns=custom_categorical,
            numerical_columns=custom_numerical,
            target_column=custom_target,
            test_size=0.3,
            random_state=123
        )

        assert preprocessor.columns_to_drop == custom_columns_to_drop
        assert preprocessor.categorical_columns == custom_categorical
        assert preprocessor.numerical_columns == custom_numerical
        assert preprocessor.target_column == custom_target
        assert preprocessor.test_size == 0.3
        assert preprocessor.random_state == 123

    def test_validate_input_valid_data(self):
        """Test input validation with valid data."""
        preprocessor = DataPreprocessor()

        # Should not raise an exception
        preprocessor.validate_input(self.sample_data)

    def test_validate_input_empty_dataframe(self):
        """Test input validation with empty DataFrame."""
        preprocessor = DataPreprocessor()
        empty_df = pd.DataFrame()

        with pytest.raises(ValueError, match="Input DataFrame is empty"):
            preprocessor.validate_input(empty_df)

    def test_validate_input_missing_target(self):
        """Test input validation with missing target column."""
        preprocessor = DataPreprocessor()
        df_no_target = self.sample_data.drop('Exited', axis=1)

        with pytest.raises(ValueError, match="Target column 'Exited' not found"):
            preprocessor.validate_input(df_no_target)

    def test_validate_input_missing_categorical_columns(self):
        """Test input validation with missing categorical columns."""
        preprocessor = DataPreprocessor()
        df_no_cat = self.sample_data.drop(['Geography', 'Gender'], axis=1)

        with pytest.raises(ValueError, match="Missing categorical columns"):
            preprocessor.validate_input(df_no_cat)

    def test_validate_input_missing_numerical_columns(self):
        """Test input validation with missing numerical columns."""
        preprocessor = DataPreprocessor()
        df_no_num = self.sample_data.drop(['CreditScore', 'Age'], axis=1)

        with pytest.raises(ValueError, match="Missing numerical columns"):
            preprocessor.validate_input(df_no_num)

    def test_drop_unnecessary_columns(self):
        """Test dropping unnecessary columns."""
        preprocessor = DataPreprocessor()

        result = preprocessor.drop_unnecessary_columns(self.sample_data)

        assert 'RowNumber' not in result.columns
        assert 'CustomerId' not in result.columns
        assert 'Surname' not in result.columns
        assert 'Geography' in result.columns
        assert 'Exited' in result.columns
        assert result.shape[0] == self.sample_data.shape[0]

    def test_drop_unnecessary_columns_missing_columns(self):
        """Test dropping columns when some don't exist."""
        preprocessor = DataPreprocessor()
        df_subset = self.sample_data[['Geography', 'Gender', 'Exited']].copy()

        result = preprocessor.drop_unnecessary_columns(df_subset)

        # Should not raise error and should return the same data
        assert result.equals(df_subset)

    def test_encode_categorical_features_fit_transform(self):
        """Test categorical encoding with fit=True."""
        preprocessor = DataPreprocessor()
        df_clean = preprocessor.drop_unnecessary_columns(self.sample_data)

        result = preprocessor.encode_categorical_features(df_clean, fit=True)

        # Check that original categorical columns are removed
        assert 'Geography' not in result.columns
        assert 'Gender' not in result.columns

        # Check that encoded columns are present
        encoded_geo_cols = [col for col in result.columns if col.startswith('Geography_')]
        encoded_gender_cols = [col for col in result.columns if col.startswith('Gender_')]

        assert len(encoded_geo_cols) > 0
        assert len(encoded_gender_cols) > 0

        # Check that numerical columns are preserved
        assert 'CreditScore' in result.columns
        assert 'Age' in result.columns

    def test_encode_categorical_features_transform_only(self):
        """Test categorical encoding with fit=False."""
        preprocessor = DataPreprocessor()
        df_clean = preprocessor.drop_unnecessary_columns(self.sample_data)

        # First fit the encoder
        preprocessor.encode_categorical_features(df_clean, fit=True)

        # Then transform new data
        new_data = df_clean.iloc[:2].copy()  # Use subset of data
        result = preprocessor.encode_categorical_features(new_data, fit=False)

        # Check results
        assert 'Geography' not in result.columns
        assert 'Gender' not in result.columns
        assert result.shape[0] == 2

    def test_scale_numerical_features_fit_transform(self):
        """Test numerical scaling with fit=True."""
        preprocessor = DataPreprocessor()
        df_clean = preprocessor.drop_unnecessary_columns(self.sample_data)

        result = preprocessor.scale_numerical_features(df_clean, fit=True)

        # Check that numerical columns are scaled (mean should be close to 0)
        for col in preprocessor.numerical_columns:
            if col in result.columns:
                assert abs(result[col].mean()) < 0.1  # Should be close to 0

        # Check that non-numerical columns are preserved
        assert 'Geography' in result.columns
        assert 'Exited' in result.columns

    def test_scale_numerical_features_transform_only(self):
        """Test numerical scaling with fit=False."""
        preprocessor = DataPreprocessor()
        df_clean = preprocessor.drop_unnecessary_columns(self.sample_data)

        # First fit the scaler
        preprocessor.scale_numerical_features(df_clean, fit=True)

        # Then transform new data
        new_data = df_clean.iloc[:2].copy()
        result = preprocessor.scale_numerical_features(new_data, fit=False)

        # Check that scaling was applied
        assert result.shape[0] == 2
        for col in preprocessor.numerical_columns:
            if col in result.columns:
                # Values should be different from original (scaled)
                assert not result[col].equals(new_data[col])

    def test_prepare_target_variable(self):
        """Test target variable preparation."""
        preprocessor = DataPreprocessor()

        X, y = preprocessor.prepare_target_variable(self.sample_data)

        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert 'Exited' not in X.columns
        assert y.name == 'Exited'
        assert len(X) == len(y)
        assert len(X) == len(self.sample_data)

    def test_prepare_target_variable_missing_target(self):
        """Test target variable preparation with missing target."""
        preprocessor = DataPreprocessor()
        df_no_target = self.sample_data.drop('Exited', axis=1)

        with pytest.raises(ValueError, match="Target column 'Exited' not found"):
            preprocessor.prepare_target_variable(df_no_target)

    def test_fit_method(self):
        """Test the fit method."""
        preprocessor = DataPreprocessor()

        result = preprocessor.fit(self.sample_data)

        assert result is preprocessor  # Should return self
        assert preprocessor.is_fitted
        assert preprocessor.feature_names is not None
        assert len(preprocessor.feature_names) > 0

    def test_transform_method_after_fit(self):
        """Test the transform method after fitting."""
        preprocessor = DataPreprocessor()
        preprocessor.fit(self.sample_data)

        result = preprocessor.transform(self.sample_data)

        assert isinstance(result, pd.DataFrame)
        assert result.shape[0] == self.sample_data.shape[0]
        # Should not contain dropped columns
        assert 'RowNumber' not in result.columns
        assert 'CustomerId' not in result.columns
        assert 'Surname' not in result.columns

    def test_transform_method_without_fit(self):
        """Test the transform method without fitting first."""
        preprocessor = DataPreprocessor()

        with pytest.raises(ValueError, match="Preprocessor must be fitted before transform"):
            preprocessor.transform(self.sample_data)

    def test_fit_transform_method(self):
        """Test the fit_transform method."""
        preprocessor = DataPreprocessor()

        result = preprocessor.fit_transform(self.sample_data)

        assert isinstance(result, pd.DataFrame)
        assert preprocessor.is_fitted
        assert result.shape[0] == self.sample_data.shape[0]

    def test_preprocess_full_dataset(self):
        """Test complete preprocessing pipeline."""
        preprocessor = DataPreprocessor()

        X, y = preprocessor.preprocess_full_dataset(self.sample_data)

        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert preprocessor.is_fitted
        assert len(X) == len(y)
        assert len(X) == len(self.sample_data)

        # Check that preprocessing steps were applied
        assert 'RowNumber' not in X.columns
        assert 'Geography' not in X.columns  # Should be encoded
        assert 'Gender' not in X.columns     # Should be encoded

        # Check for encoded columns
        geo_encoded = any(col.startswith('Geography_') for col in X.columns)
        gender_encoded = any(col.startswith('Gender_') for col in X.columns)
        assert geo_encoded
        assert gender_encoded

    def test_split_data(self):
        """Test data splitting."""
        preprocessor = DataPreprocessor(test_size=0.4, random_state=42)
        X, y = preprocessor.preprocess_full_dataset(self.sample_data)

        X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)

        assert len(X_train) + len(X_test) == len(X)
        assert len(y_train) + len(y_test) == len(y)
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)

        # Check approximate split ratio
        expected_test_size = int(len(X) * 0.4)
        assert abs(len(X_test) - expected_test_size) <= 1  # Allow for rounding

    def test_get_feature_names(self):
        """Test getting feature names."""
        preprocessor = DataPreprocessor()
        preprocessor.fit(self.sample_data)

        feature_names = preprocessor.get_feature_names()

        assert isinstance(feature_names, list)
        assert len(feature_names) > 0
        # Should not contain target column
        assert 'Exited' not in feature_names

    def test_get_feature_names_not_fitted(self):
        """Test getting feature names before fitting."""
        preprocessor = DataPreprocessor()

        with pytest.raises(ValueError, match="Preprocessor must be fitted first"):
            preprocessor.get_feature_names()

    def test_get_preprocessing_summary(self):
        """Test getting preprocessing summary."""
        preprocessor = DataPreprocessor()
        preprocessor.fit(self.sample_data)

        summary = preprocessor.get_preprocessing_summary()

        assert isinstance(summary, dict)
        assert 'columns_dropped' in summary
        assert 'categorical_columns_encoded' in summary
        assert 'numerical_columns_scaled' in summary
        assert 'target_column' in summary
        assert 'is_fitted' in summary
        assert summary['is_fitted'] is True

    def test_preprocessing_with_minimal_data(self):
        """Test preprocessing with minimal valid data."""
        preprocessor = DataPreprocessor(
            columns_to_drop=[],  # No columns to drop
            categorical_columns=['Geography', 'Gender'],
            numerical_columns=['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
        )

        X, y = preprocessor.preprocess_full_dataset(self.minimal_data)

        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert len(X) == len(self.minimal_data)

    def test_preprocessing_preserves_index(self):
        """Test that preprocessing preserves DataFrame index relationships."""
        preprocessor = DataPreprocessor()

        # Set custom index
        df_with_index = self.sample_data.copy()
        df_with_index.index = range(100, 100 + len(df_with_index))

        X, y = preprocessor.preprocess_full_dataset(df_with_index)

        # After preprocessing, indices should still align
        assert len(X) == len(y)


class TestConvenienceFunction:
    """Test cases for convenience functions."""

    def setup_method(self):
        """Set up test fixtures."""
        self.sample_data = pd.DataFrame({
            'RowNumber': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'CustomerId': [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
            'Surname': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
            'CreditScore': [600, 650, 700, 750, 800, 550, 580, 620, 680, 720],
            'Geography': ['France', 'Spain', 'Germany', 'France', 'Spain', 'Germany', 'France', 'Spain', 'Germany', 'France'],
            'Gender': ['Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female'],
            'Age': [25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
            'Tenure': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'Balance': [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000],
            'NumOfProducts': [1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
            'HasCrCard': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            'IsActiveMember': [1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
            'EstimatedSalary': [30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000, 110000, 120000],
            'Exited': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        })

    def test_preprocess_churn_data_default_parameters(self):
        """Test preprocess_churn_data with default parameters."""
        X_train, X_test, y_train, y_test = preprocess_churn_data(self.sample_data)

        assert isinstance(X_train, pd.DataFrame)
        assert isinstance(X_test, pd.DataFrame)
        assert isinstance(y_train, pd.Series)
        assert isinstance(y_test, pd.Series)

        # Check that all data is accounted for
        total_samples = len(X_train) + len(X_test)
        assert total_samples == len(self.sample_data)

        # Check that train/test split is approximately correct (default 0.2 test)
        expected_test_size = int(len(self.sample_data) * 0.2)
        assert abs(len(X_test) - expected_test_size) <= 1

    def test_preprocess_churn_data_custom_parameters(self):
        """Test preprocess_churn_data with custom parameters."""
        X_train, X_test, y_train, y_test = preprocess_churn_data(
            self.sample_data,
            test_size=0.3,
            random_state=123
        )

        # Check custom test size
        expected_test_size = int(len(self.sample_data) * 0.3)
        assert abs(len(X_test) - expected_test_size) <= 1


class TestEdgeCases:
    """Test edge cases and error scenarios."""

    def test_single_category_encoding(self):
        """Test encoding when categorical column has only one category."""
        data = pd.DataFrame({
            'Geography': ['France', 'France', 'France'],
            'Gender': ['Male', 'Female', 'Male'],
            'CreditScore': [600, 650, 700],
            'Age': [30, 40, 50],
            'Tenure': [1, 2, 3],
            'Balance': [1000, 2000, 3000],
            'NumOfProducts': [1, 2, 1],
            'EstimatedSalary': [50000, 60000, 70000],
            'Exited': [0, 1, 0]
        })

        preprocessor = DataPreprocessor(columns_to_drop=[])
        X, y = preprocessor.preprocess_full_dataset(data)

        assert isinstance(X, pd.DataFrame)
        assert len(X) == len(data)

    def test_all_numerical_zero_variance(self):
        """Test scaling when numerical columns have zero variance."""
        data = pd.DataFrame({
            'Geography': ['France', 'Spain', 'Germany'],
            'Gender': ['Male', 'Female', 'Male'],
            'CreditScore': [600, 600, 600],  # Same values
            'Age': [30, 30, 30],              # Same values
            'Tenure': [1, 2, 3],              # Different values
            'Balance': [1000, 1000, 1000],    # Same values
            'NumOfProducts': [1, 1, 1],       # Same values
            'EstimatedSalary': [50000, 50000, 50000],  # Same values
            'Exited': [0, 1, 0]
        })

        preprocessor = DataPreprocessor(columns_to_drop=[])

        # Should handle zero variance gracefully
        X, y = preprocessor.preprocess_full_dataset(data)
        assert isinstance(X, pd.DataFrame)

    def test_missing_optional_columns(self):
        """Test preprocessing when some optional columns are missing."""
        # Data missing HasCrCard and IsActiveMember
        data = pd.DataFrame({
            'Geography': ['France', 'Spain'],
            'Gender': ['Male', 'Female'],
            'CreditScore': [600, 700],
            'Age': [30, 40],
            'Tenure': [1, 2],
            'Balance': [1000, 2000],
            'NumOfProducts': [1, 2],
            'EstimatedSalary': [50000, 60000],
            'Exited': [0, 1]
        })

        preprocessor = DataPreprocessor(columns_to_drop=[])
        X, y = preprocessor.preprocess_full_dataset(data)

        assert isinstance(X, pd.DataFrame)
        assert len(X) == len(data)

    def test_large_dataset_performance(self):
        """Test preprocessing with a larger dataset."""
        # Create larger dataset
        n_samples = 1000
        large_data = pd.DataFrame({
            'Geography': np.random.choice(['France', 'Spain', 'Germany'], n_samples),
            'Gender': np.random.choice(['Male', 'Female'], n_samples),
            'CreditScore': np.random.randint(300, 850, n_samples),
            'Age': np.random.randint(18, 95, n_samples),
            'Tenure': np.random.randint(0, 10, n_samples),
            'Balance': np.random.uniform(0, 250000, n_samples),
            'NumOfProducts': np.random.randint(1, 5, n_samples),
            'EstimatedSalary': np.random.uniform(0, 200000, n_samples),
            'Exited': np.random.choice([0, 1], n_samples)
        })

        preprocessor = DataPreprocessor(columns_to_drop=[])

        # Should handle large dataset efficiently
        start_time = pd.Timestamp.now()
        X, y = preprocessor.preprocess_full_dataset(large_data)
        end_time = pd.Timestamp.now()

        processing_time = (end_time - start_time).total_seconds()

        assert isinstance(X, pd.DataFrame)
        assert len(X) == n_samples
        assert processing_time < 10  # Should process within reasonable time


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
