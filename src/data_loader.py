"""
Data loading module for churn prediction analysis.

This module handles downloading and loading the churn modelling dataset from Kaggle.
"""

import os
import logging
from pathlib import Path
from typing import Optional
import pandas as pd
import kagglehub


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Handle data loading operations for the churn prediction project."""

    def __init__(self, dataset_name: str = "shrutimechlearn/churn-modelling",
                 filename: str = "Churn_Modelling.csv",
                 data_dir: Optional[str] = None):
        """
        Initialize DataLoader.

        Args:
            dataset_name: Kaggle dataset identifier
            filename: CSV filename within the dataset
            data_dir: Local directory to store data (optional)
        """
        self.dataset_name = dataset_name
        self.filename = filename
        self.data_dir = data_dir
        self._data_path = None

    def download_dataset(self, force_download: bool = False) -> str:
        """
        Download dataset from Kaggle.

        Args:
            force_download: Whether to force re-download even if data exists

        Returns:
            Path to the downloaded dataset directory

        Raises:
            Exception: If download fails
        """
        try:
            logger.info(f"Downloading dataset: {self.dataset_name}")

            if self.data_dir and not force_download:
                # Check if data already exists locally
                local_file_path = Path(self.data_dir) / self.filename
                if local_file_path.exists():
                    logger.info(f"Dataset already exists at: {local_file_path}")
                    self._data_path = str(local_file_path.parent)
                    return self._data_path

            # Download from Kaggle
            download_path = kagglehub.dataset_download(self.dataset_name)
            self._data_path = download_path

            # Copy to local data directory if specified
            if self.data_dir:
                local_data_dir = Path(self.data_dir)
                local_data_dir.mkdir(parents=True, exist_ok=True)

                source_file = Path(download_path) / self.filename
                target_file = local_data_dir / self.filename

                if source_file.exists():
                    # Copy file to local directory
                    import shutil
                    shutil.copy2(source_file, target_file)
                    self._data_path = str(local_data_dir)
                    logger.info(f"Dataset copied to: {target_file}")

            logger.info(f"Dataset downloaded successfully to: {self._data_path}")
            return self._data_path

        except Exception as e:
            logger.error(f"Failed to download dataset: {str(e)}")
            raise

    def load_data(self, force_download: bool = False) -> pd.DataFrame:
        """
        Load the dataset as a pandas DataFrame.

        Args:
            force_download: Whether to force re-download the dataset

        Returns:
            pandas DataFrame containing the churn data

        Raises:
            FileNotFoundError: If the dataset file is not found
            Exception: If loading fails
        """
        try:
            # Ensure dataset is downloaded
            if self._data_path is None or force_download:
                self.download_dataset(force_download=force_download)

            # Construct full file path
            file_path = Path(self._data_path) / self.filename

            if not file_path.exists():
                raise FileNotFoundError(f"Dataset file not found: {file_path}")

            logger.info(f"Loading data from: {file_path}")

            # Load CSV file
            df = pd.read_csv(file_path)

            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            logger.info(f"Columns: {list(df.columns)}")

            return df

        except Exception as e:
            logger.error(f"Failed to load data: {str(e)}")
            raise

    def get_data_info(self) -> dict:
        """
        Get information about the dataset.

        Returns:
            Dictionary with dataset information
        """
        try:
            df = self.load_data()

            info = {
                "shape": df.shape,
                "columns": list(df.columns),
                "dtypes": df.dtypes.to_dict(),
                "missing_values": df.isnull().sum().to_dict(),
                "memory_usage": df.memory_usage(deep=True).sum(),
                "file_path": str(Path(self._data_path) / self.filename) if self._data_path else None
            }

            return info

        except Exception as e:
            logger.error(f"Failed to get data info: {str(e)}")
            raise

    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate the loaded dataset.

        Args:
            df: DataFrame to validate

        Returns:
            True if data is valid, False otherwise
        """
        try:
            # Basic validation checks
            if df.empty:
                logger.warning("Dataset is empty")
                return False

            # Check if expected columns exist (based on churn dataset)
            expected_columns = [
                'CustomerId', 'Surname', 'CreditScore', 'Geography', 'Gender',
                'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard',
                'IsActiveMember', 'EstimatedSalary', 'Exited'
            ]

            missing_columns = set(expected_columns) - set(df.columns)
            if missing_columns:
                logger.warning(f"Missing expected columns: {missing_columns}")
                return False

            # Check for target variable
            if 'Exited' not in df.columns:
                logger.error("Target variable 'Exited' not found in dataset")
                return False

            logger.info("Data validation passed")
            return True

        except Exception as e:
            logger.error(f"Data validation failed: {str(e)}")
            return False


def load_churn_data(data_dir: Optional[str] = None, force_download: bool = False) -> pd.DataFrame:
    """
    Convenience function to load churn dataset.

    Args:
        data_dir: Local directory to store/load data
        force_download: Whether to force re-download

    Returns:
        pandas DataFrame with churn data
    """
    loader = DataLoader(data_dir=data_dir)
    return loader.load_data(force_download=force_download)


if __name__ == "__main__":
    # Example usage
    loader = DataLoader(data_dir="data")
    df = loader.load_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Dataset info: {loader.get_data_info()}")
