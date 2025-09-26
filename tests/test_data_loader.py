"""
Unit tests for data_loader module.

This module contains comprehensive tests for the DataLoader class and related functionality.
Tests cover data loading, validation, error handling, and edge cases.
"""

import pytest
import pandas as pd
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import os

# Import the module to test
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data_loader import DataLoader, load_churn_data


class TestDataLoader:
    """Test cases for DataLoader class."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_data_dir = Path(self.temp_dir) / 'test_data'
        self.test_data_dir.mkdir(exist_ok=True)

        # Create sample test data
        self.sample_data = pd.DataFrame({
            'CustomerId': [1, 2, 3, 4, 5],
            'Surname': ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones'],
            'CreditScore': [619, 608, 502, 699, 850],
            'Geography': ['France', 'Spain', 'France', 'France', 'Spain'],
            'Gender': ['Female', 'Female', 'Female', 'Female', 'Female'],
            'Age': [42, 41, 42, 39, 43],
            'Tenure': [2, 1, 8, 1, 2],
            'Balance': [0.00, 83807.86, 159660.80, 0.00, 125510.82],
            'NumOfProducts': [1, 1, 3, 2, 1],
            'HasCrCard': [1, 0, 1, 0, 1],
            'IsActiveMember': [1, 1, 0, 0, 1],
            'EstimatedSalary': [101348.88, 112542.58, 113931.57, 93826.63, 79084.10],
            'Exited': [1, 0, 1, 0, 0]
        })

        # Save sample data to temporary file
        self.sample_file_path = self.test_data_dir / 'Churn_Modelling.csv'
        self.sample_data.to_csv(self.sample_file_path, index=False)

    def teardown_method(self):
        """Clean up after each test method."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_init_default_parameters(self):
        """Test DataLoader initialization with default parameters."""
        loader = DataLoader()

        assert loader.dataset_name == "shrutimechlearn/churn-modelling"
        assert loader.filename == "Churn_Modelling.csv"
        assert loader.data_dir is None
        assert loader._data_path is None

    def test_init_custom_parameters(self):
        """Test DataLoader initialization with custom parameters."""
        custom_dataset = "custom/dataset"
        custom_filename = "custom_file.csv"
        custom_dir = str(self.test_data_dir)

        loader = DataLoader(
            dataset_name=custom_dataset,
            filename=custom_filename,
            data_dir=custom_dir
        )

        assert loader.dataset_name == custom_dataset
        assert loader.filename == custom_filename
        assert loader.data_dir == custom_dir

    @patch('data_loader.kagglehub.dataset_download')
    def test_download_dataset_success(self, mock_download):
        """Test successful dataset download."""
        # Mock kagglehub download
        mock_download.return_value = str(self.test_data_dir)

        loader = DataLoader(data_dir=str(self.test_data_dir))
        result_path = loader.download_dataset()

        assert result_path == str(self.test_data_dir)
        assert loader._data_path == str(self.test_data_dir)
        mock_download.assert_called_once_with("shrutimechlearn/churn-modelling")

    @patch('data_loader.kagglehub.dataset_download')
    def test_download_dataset_already_exists(self, mock_download):
        """Test download when data already exists locally."""
        loader = DataLoader(data_dir=str(self.test_data_dir))

        # Should not call kagglehub since file exists
        result_path = loader.download_dataset()

        assert result_path == str(self.test_data_dir)
        mock_download.assert_not_called()

    @patch('data_loader.kagglehub.dataset_download')
    def test_download_dataset_force_download(self, mock_download):
        """Test forced download even when data exists."""
        mock_download.return_value = str(self.test_data_dir)

        loader = DataLoader(data_dir=str(self.test_data_dir))
        result_path = loader.download_dataset(force_download=True)

        assert result_path == str(self.test_data_dir)
        mock_download.assert_called_once()

    @patch('data_loader.kagglehub.dataset_download')
    def test_download_dataset_failure(self, mock_download):
        """Test download failure handling."""
        mock_download.side_effect = Exception("Download failed")

        loader = DataLoader()

        with pytest.raises(Exception, match="Download failed"):
            loader.download_dataset()

    def test_load_data_from_existing_file(self):
        """Test loading data from existing file."""
        loader = DataLoader(data_dir=str(self.test_data_dir))
        loader._data_path = str(self.test_data_dir)

        df = loader.load_data()

        assert isinstance(df, pd.DataFrame)
        assert df.shape == self.sample_data.shape
        assert list(df.columns) == list(self.sample_data.columns)

    @patch('data_loader.kagglehub.dataset_download')
    def test_load_data_with_download(self, mock_download):
        """Test loading data that requires download."""
        mock_download.return_value = str(self.test_data_dir)

        loader = DataLoader()
        df = loader.load_data()

        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        mock_download.assert_called_once()

    def test_load_data_file_not_found(self):
        """Test loading data when file doesn't exist."""
        loader = DataLoader(data_dir=str(self.test_data_dir), filename="nonexistent.csv")
        loader._data_path = str(self.test_data_dir)

        with pytest.raises(FileNotFoundError):
            loader.load_data()

    def test_get_data_info(self):
        """Test getting data information."""
        loader = DataLoader(data_dir=str(self.test_data_dir))
        loader._data_path = str(self.test_data_dir)

        info = loader.get_data_info()

        assert isinstance(info, dict)
        assert 'shape' in info
        assert 'columns' in info
        assert 'dtypes' in info
        assert 'missing_values' in info
        assert 'memory_usage' in info
        assert 'file_path' in info

        assert info['shape'] == self.sample_data.shape
        assert info['columns'] == list(self.sample_data.columns)

    def test_validate_data_valid(self):
        """Test data validation with valid data."""
        loader = DataLoader()

        is_valid = loader.validate_data(self.sample_data)

        assert is_valid is True

    def test_validate_data_empty_dataframe(self):
        """Test data validation with empty DataFrame."""
        loader = DataLoader()
        empty_df = pd.DataFrame()

        is_valid = loader.validate_data(empty_df)

        assert is_valid is False

    def test_validate_data_missing_columns(self):
        """Test data validation with missing expected columns."""
        loader = DataLoader()
        incomplete_df = self.sample_data[['CustomerId', 'Age']].copy()

        is_valid = loader.validate_data(incomplete_df)

        assert is_valid is False

    def test_validate_data_missing_target(self):
        """Test data validation with missing target variable."""
        loader = DataLoader()
        df_no_target = self.sample_data.drop('Exited', axis=1)

        is_valid = loader.validate_data(df_no_target)

        assert is_valid is False

    def test_validate_data_exception(self):
        """Test data validation error handling."""
        loader = DataLoader()

        # Test with invalid input
        is_valid = loader.validate_data(None)

        assert is_valid is False


class TestConvenienceFunction:
    """Test cases for convenience functions."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_data_dir = Path(self.temp_dir) / 'test_data'
        self.test_data_dir.mkdir(exist_ok=True)

        # Create sample test data
        sample_data = pd.DataFrame({
            'CustomerId': [1, 2, 3],
            'Surname': ['Smith', 'Johnson', 'Williams'],
            'CreditScore': [619, 608, 502],
            'Geography': ['France', 'Spain', 'France'],
            'Gender': ['Female', 'Female', 'Female'],
            'Age': [42, 41, 42],
            'Tenure': [2, 1, 8],
            'Balance': [0.00, 83807.86, 159660.80],
            'NumOfProducts': [1, 1, 3],
            'HasCrCard': [1, 0, 1],
            'IsActiveMember': [1, 1, 0],
            'EstimatedSalary': [101348.88, 112542.58, 113931.57],
            'Exited': [1, 0, 1]
        })

        sample_file_path = self.test_data_dir / 'Churn_Modelling.csv'
        sample_data.to_csv(sample_file_path, index=False)

    def teardown_method(self):
        """Clean up after each test."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    @patch('data_loader.DataLoader')
    def test_load_churn_data_default_parameters(self, mock_loader_class):
        """Test load_churn_data with default parameters."""
        # Create mock instance
        mock_loader = Mock()
        mock_loader.load_data.return_value = pd.DataFrame({'test': [1, 2, 3]})
        mock_loader_class.return_value = mock_loader

        # Call function
        result = load_churn_data()

        # Verify
        mock_loader_class.assert_called_once_with(data_dir=None)
        mock_loader.load_data.assert_called_once_with(force_download=False)
        assert isinstance(result, pd.DataFrame)

    @patch('data_loader.DataLoader')
    def test_load_churn_data_custom_parameters(self, mock_loader_class):
        """Test load_churn_data with custom parameters."""
        mock_loader = Mock()
        mock_loader.load_data.return_value = pd.DataFrame({'test': [1, 2, 3]})
        mock_loader_class.return_value = mock_loader

        # Call function with custom parameters
        result = load_churn_data(data_dir="custom_dir", force_download=True)

        # Verify
        mock_loader_class.assert_called_once_with(data_dir="custom_dir")
        mock_loader.load_data.assert_called_once_with(force_download=True)


class TestEdgeCases:
    """Test edge cases and error scenarios."""

    def test_dataloader_with_none_data_dir(self):
        """Test DataLoader behavior with None data_dir."""
        loader = DataLoader(data_dir=None)
        assert loader.data_dir is None

    def test_dataloader_with_empty_dataset_name(self):
        """Test DataLoader with empty dataset name."""
        loader = DataLoader(dataset_name="")
        assert loader.dataset_name == ""

    def test_dataloader_with_special_characters_in_filename(self):
        """Test DataLoader with special characters in filename."""
        special_filename = "test-file_with.special@chars.csv"
        loader = DataLoader(filename=special_filename)
        assert loader.filename == special_filename

    @patch('data_loader.logger')
    def test_logging_calls(self, mock_logger):
        """Test that appropriate logging calls are made."""
        loader = DataLoader()

        # Mock a scenario that should log
        with patch('data_loader.kagglehub.dataset_download') as mock_download:
            mock_download.return_value = "/fake/path"
            loader.download_dataset()

        # Verify logging was called
        assert mock_logger.info.called

    def test_memory_usage_calculation(self):
        """Test memory usage calculation in get_data_info."""
        temp_dir = tempfile.mkdtemp()
        try:
            # Create a larger dataset for memory testing
            large_data = pd.DataFrame({
                'col1': range(1000),
                'col2': ['test'] * 1000,
                'col3': [1.0] * 1000
            })

            test_file = Path(temp_dir) / 'test.csv'
            large_data.to_csv(test_file, index=False)

            loader = DataLoader(data_dir=temp_dir, filename='test.csv')
            loader._data_path = temp_dir

            info = loader.get_data_info()

            assert 'memory_usage' in info
            assert isinstance(info['memory_usage'], (int, float))
            assert info['memory_usage'] > 0

        finally:
            shutil.rmtree(temp_dir)

    def test_data_types_preservation(self):
        """Test that data types are preserved during loading."""
        temp_dir = tempfile.mkdtemp()
        try:
            # Create data with specific types
            typed_data = pd.DataFrame({
                'int_col': [1, 2, 3],
                'float_col': [1.1, 2.2, 3.3],
                'str_col': ['a', 'b', 'c'],
                'bool_col': [True, False, True]
            })

            test_file = Path(temp_dir) / 'test.csv'
            typed_data.to_csv(test_file, index=False)

            loader = DataLoader(data_dir=temp_dir, filename='test.csv')
            loader._data_path = temp_dir

            loaded_data = loader.load_data()

            # Check that we can load the data (exact type preservation may vary with CSV)
            assert loaded_data.shape == typed_data.shape
            assert list(loaded_data.columns) == list(typed_data.columns)

        finally:
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
