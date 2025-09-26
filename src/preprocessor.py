"""
Data preprocessing module for churn prediction analysis.

This module handles all data preprocessing steps including:
- Feature selection and removal of unnecessary columns
- Categorical variable encoding (One-hot encoding)
- Numerical feature scaling (StandardScaler)
- Target variable preparation
- Train-test splitting
"""

import logging
from typing import Tuple, List, Optional, Dict, Any
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor(BaseEstimator, TransformerMixin):
    """Handle all data preprocessing operations for churn prediction."""

    def __init__(
        self,
        columns_to_drop: Optional[List[str]] = None,
        categorical_columns: Optional[List[str]] = None,
        numerical_columns: Optional[List[str]] = None,
        target_column: str = 'Exited',
        test_size: float = 0.2,
        random_state: int = 42
    ):
        """
        Initialize DataPreprocessor.

        Args:
            columns_to_drop: List of columns to drop from dataset
            categorical_columns: List of categorical columns to encode
            numerical_columns: List of numerical columns to scale
            target_column: Name of target variable column
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
        """
        self.columns_to_drop = columns_to_drop or ['RowNumber', 'CustomerId', 'Surname']
        self.categorical_columns = categorical_columns or ['Geography', 'Gender']
        self.numerical_columns = numerical_columns or [
            'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary'
        ]
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state

        # Initialize preprocessors
        self.one_hot_encoder = OneHotEncoder(sparse_output=False, drop='first')
        self.standard_scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        # Store fitted state
        self.is_fitted = False
        self.feature_names = None
        self.encoded_feature_names = None

    def validate_input(self, df: pd.DataFrame) -> None:
        """
        Validate input DataFrame.

        Args:
            df: Input DataFrame to validate

        Raises:
            ValueError: If validation fails
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty")

        # Check if target column exists
        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in DataFrame")

        # Check if categorical columns exist
        missing_cat_cols = set(self.categorical_columns) - set(df.columns)
        if missing_cat_cols:
            raise ValueError(f"Missing categorical columns: {missing_cat_cols}")

        # Check if numerical columns exist
        missing_num_cols = set(self.numerical_columns) - set(df.columns)
        if missing_num_cols:
            raise ValueError(f"Missing numerical columns: {missing_num_cols}")

        logger.info("Input validation passed")

    def drop_unnecessary_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop unnecessary columns from DataFrame.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with unnecessary columns removed
        """
        columns_to_drop = [col for col in self.columns_to_drop if col in df.columns]
        if columns_to_drop:
            df = df.drop(columns=columns_to_drop)
            logger.info(f"Dropped columns: {columns_to_drop}")
        return df

    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features using OneHotEncoder.

        Args:
            df: Input DataFrame
            fit: Whether to fit the encoder (True for training data)

        Returns:
            DataFrame with encoded categorical features
        """
        df = df.copy()

        for col in self.categorical_columns:
            if col not in df.columns:
                logger.warning(f"Categorical column '{col}' not found, skipping")
                continue

            if fit:
                # Fit and transform
                encoded_data = self.one_hot_encoder.fit_transform(df[[col]])
                feature_names = self.one_hot_encoder.get_feature_names_out([col])
            else:
                # Transform only
                encoded_data = self.one_hot_encoder.transform(df[[col]])
                feature_names = self.one_hot_encoder.get_feature_names_out([col])

            # Create DataFrame with encoded features
            encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=df.index)

            # Drop original column and concat encoded features
            df = df.drop(columns=[col])
            df = pd.concat([df, encoded_df], axis=1)

            logger.info(f"Encoded categorical column '{col}' into {len(feature_names)} features")

        return df

    def scale_numerical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler.

        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler (True for training data)

        Returns:
            DataFrame with scaled numerical features
        """
        df = df.copy()

        numerical_cols_present = [col for col in self.numerical_columns if col in df.columns]

        if not numerical_cols_present:
            logger.warning("No numerical columns found for scaling")
            return df

        if fit:
            # Fit and transform
            df[numerical_cols_present] = self.standard_scaler.fit_transform(df[numerical_cols_present])
        else:
            # Transform only
            df[numerical_cols_present] = self.standard_scaler.transform(df[numerical_cols_present])

        logger.info(f"Scaled numerical columns: {numerical_cols_present}")
        return df

    def prepare_target_variable(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Separate features and target variable.

        Args:
            df: Input DataFrame

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found")

        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]

        logger.info(f"Prepared features (shape: {X.shape}) and target (shape: {y.shape})")
        return X, y

    def fit(self, X: pd.DataFrame, y=None):
        """
        Fit the preprocessor on training data.

        Args:
            X: Features DataFrame
            y: Target variable (not used)

        Returns:
            self
        """
        logger.info("Fitting preprocessor...")

        # Validate input
        self.validate_input(X)

        # Process data to fit encoders and scalers
        X_processed = self.drop_unnecessary_columns(X.copy())
        X_processed = self.encode_categorical_features(X_processed, fit=True)
        X_processed = self.scale_numerical_features(X_processed, fit=True)

        # Store feature names
        self.feature_names = list(X_processed.drop(columns=[self.target_column], errors='ignore').columns)
        self.is_fitted = True

        logger.info("Preprocessor fitted successfully")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessor.

        Args:
            X: Features DataFrame

        Returns:
            Preprocessed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")

        logger.info("Transforming data...")

        # Apply preprocessing steps
        X_processed = self.drop_unnecessary_columns(X.copy())
        X_processed = self.encode_categorical_features(X_processed, fit=False)
        X_processed = self.scale_numerical_features(X_processed, fit=False)

        logger.info(f"Data transformed. Shape: {X_processed.shape}")
        return X_processed

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """
        Fit preprocessor and transform data in one step.

        Args:
            X: Features DataFrame
            y: Target variable (not used)

        Returns:
            Preprocessed DataFrame
        """
        return self.fit(X, y).transform(X)

    def preprocess_full_dataset(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Complete preprocessing pipeline for the full dataset.

        Args:
            df: Input DataFrame

        Returns:
            Tuple of (preprocessed features, target variable)
        """
        logger.info("Starting full dataset preprocessing...")

        # Validate input
        self.validate_input(df)

        # Apply preprocessing steps
        df_processed = self.drop_unnecessary_columns(df.copy())
        df_processed = self.encode_categorical_features(df_processed, fit=True)
        df_processed = self.scale_numerical_features(df_processed, fit=True)

        # Separate features and target
        X, y = self.prepare_target_variable(df_processed)

        # Store feature names and mark as fitted
        self.feature_names = list(X.columns)
        self.is_fitted = True

        logger.info(f"Full preprocessing completed. Features shape: {X.shape}, Target shape: {y.shape}")
        return X, y

    def split_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and testing sets.

        Args:
            X: Features DataFrame
            y: Target Series

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )

        logger.info(f"Data split - Train: {X_train.shape}, Test: {X_test.shape}")
        return X_train, X_test, y_train, y_test

    def get_feature_names(self) -> List[str]:
        """
        Get feature names after preprocessing.

        Returns:
            List of feature names
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted first")
        return self.feature_names.copy()

    def get_preprocessing_summary(self) -> Dict[str, Any]:
        """
        Get summary of preprocessing steps applied.

        Returns:
            Dictionary with preprocessing summary
        """
        return {
            "columns_dropped": self.columns_to_drop,
            "categorical_columns_encoded": self.categorical_columns,
            "numerical_columns_scaled": self.numerical_columns,
            "target_column": self.target_column,
            "test_size": self.test_size,
            "random_state": self.random_state,
            "is_fitted": self.is_fitted,
            "n_features_after_preprocessing": len(self.feature_names) if self.feature_names else None
        }


def preprocess_churn_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Convenience function for complete churn data preprocessing.

    Args:
        df: Input DataFrame
        test_size: Fraction for test set
        random_state: Random seed

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    preprocessor = DataPreprocessor(test_size=test_size, random_state=random_state)
    X, y = preprocessor.preprocess_full_dataset(df)
    return preprocessor.split_data(X, y)


if __name__ == "__main__":
    # Example usage
    from data_loader import load_churn_data

    # Load data
    df = load_churn_data()

    # Preprocess data
    X_train, X_test, y_train, y_test = preprocess_churn_data(df)

    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Feature names: {X_train.columns.tolist()}")
