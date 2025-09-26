"""
Data balancing module for churn prediction analysis.

This module handles class imbalance in the churn dataset using various sampling techniques:
- Under-sampling: Reduce majority class samples
- Over-sampling: Increase minority class samples
- Combined sampling: Apply both techniques sequentially
"""

import logging
from typing import Tuple, Optional, Union, Dict, Any
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataBalancer(BaseEstimator, TransformerMixin):
    """Handle class imbalance using various sampling techniques."""

    def __init__(
        self,
        strategy: str = 'combined',
        under_sampling_ratio: float = 0.4,
        over_sampling_ratio: Union[float, str] = 1.0,
        random_state: int = 42,
        use_smote: bool = False
    ):
        """
        Initialize DataBalancer.

        Args:
            strategy: Balancing strategy ('under', 'over', 'combined')
            under_sampling_ratio: Ratio for under-sampling (minority/majority)
            over_sampling_ratio: Ratio for over-sampling (minority/majority) or 'auto'
            random_state: Random seed for reproducibility
            use_smote: Whether to use SMOTE instead of random over-sampling
        """
        self.strategy = strategy.lower()
        self.under_sampling_ratio = under_sampling_ratio
        self.over_sampling_ratio = over_sampling_ratio
        self.random_state = random_state
        self.use_smote = use_smote

        # Validate strategy
        valid_strategies = ['under', 'over', 'combined']
        if self.strategy not in valid_strategies:
            raise ValueError(f"Strategy must be one of {valid_strategies}, got '{self.strategy}'")

        # Initialize samplers
        self.under_sampler = None
        self.over_sampler = None
        self.combined_sampler = None

        # Store original and balanced distributions
        self.original_distribution = None
        self.balanced_distribution = None

    def _initialize_samplers(self):
        """Initialize sampling objects based on configuration."""
        if self.strategy in ['under', 'combined']:
            self.under_sampler = RandomUnderSampler(
                sampling_strategy=self.under_sampling_ratio,
                random_state=self.random_state
            )

        if self.strategy in ['over', 'combined']:
            if self.use_smote:
                self.over_sampler = SMOTE(
                    sampling_strategy=self.over_sampling_ratio,
                    random_state=self.random_state
                )
            else:
                self.over_sampler = RandomOverSampler(
                    sampling_strategy=self.over_sampling_ratio,
                    random_state=self.random_state
                )

    def _log_distribution(self, y: pd.Series, stage: str = ""):
        """Log class distribution."""
        distribution = y.value_counts().sort_index()
        total = len(y)

        logger.info(f"{stage} Class Distribution:")
        for class_label, count in distribution.items():
            percentage = (count / total) * 100
            logger.info(f"  Class {class_label}: {count} samples ({percentage:.2f}%)")

        return distribution.to_dict()

    def get_class_distribution(self, y: pd.Series) -> Dict[int, int]:
        """
        Get class distribution from target variable.

        Args:
            y: Target variable Series

        Returns:
            Dictionary with class distribution
        """
        return y.value_counts().sort_index().to_dict()

    def validate_input(self, X: pd.DataFrame, y: pd.Series):
        """
        Validate input data.

        Args:
            X: Features DataFrame
            y: Target Series

        Raises:
            ValueError: If validation fails
        """
        if X.empty or y.empty:
            raise ValueError("Input data cannot be empty")

        if len(X) != len(y):
            raise ValueError("Features and target must have the same length")

        if X.isnull().any().any():
            raise ValueError("Features contain null values")

        if y.isnull().any():
            raise ValueError("Target contains null values")

        # Check if it's a binary classification problem
        unique_classes = y.nunique()
        if unique_classes != 2:
            logger.warning(f"Expected binary classification, found {unique_classes} classes")

    def apply_under_sampling(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply under-sampling to reduce majority class.

        Args:
            X: Features DataFrame
            y: Target Series

        Returns:
            Tuple of (resampled_X, resampled_y)
        """
        logger.info("Applying under-sampling...")

        if self.under_sampler is None:
            self.under_sampler = RandomUnderSampler(
                sampling_strategy=self.under_sampling_ratio,
                random_state=self.random_state
            )

        X_resampled, y_resampled = self.under_sampler.fit_resample(X, y)

        # Convert back to DataFrame and Series
        X_resampled = pd.DataFrame(X_resampled, columns=X.columns)
        y_resampled = pd.Series(y_resampled, name=y.name)

        logger.info(f"Under-sampling completed: {X.shape} -> {X_resampled.shape}")
        return X_resampled, y_resampled

    def apply_over_sampling(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply over-sampling to increase minority class.

        Args:
            X: Features DataFrame
            y: Target Series

        Returns:
            Tuple of (resampled_X, resampled_y)
        """
        sampling_method = "SMOTE" if self.use_smote else "random over-sampling"
        logger.info(f"Applying {sampling_method}...")

        if self.over_sampler is None:
            if self.use_smote:
                self.over_sampler = SMOTE(
                    sampling_strategy=self.over_sampling_ratio,
                    random_state=self.random_state
                )
            else:
                self.over_sampler = RandomOverSampler(
                    sampling_strategy=self.over_sampling_ratio,
                    random_state=self.random_state
                )

        X_resampled, y_resampled = self.over_sampler.fit_resample(X, y)

        # Convert back to DataFrame and Series
        X_resampled = pd.DataFrame(X_resampled, columns=X.columns)
        y_resampled = pd.Series(y_resampled, name=y.name)

        logger.info(f"{sampling_method.title()} completed: {X.shape} -> {X_resampled.shape}")
        return X_resampled, y_resampled

    def apply_combined_sampling(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply combined sampling (under-sampling first, then over-sampling).

        Args:
            X: Features DataFrame
            y: Target Series

        Returns:
            Tuple of (resampled_X, resampled_y)
        """
        logger.info("Applying combined sampling (under -> over)...")

        # First apply under-sampling
        X_under, y_under = self.apply_under_sampling(X, y)
        self._log_distribution(y_under, "After Under-sampling")

        # Then apply over-sampling
        X_final, y_final = self.apply_over_sampling(X_under, y_under)
        self._log_distribution(y_final, "After Over-sampling")

        logger.info(f"Combined sampling completed: {X.shape} -> {X_final.shape}")
        return X_final, y_final

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Fit the balancer (no actual fitting needed for samplers).

        Args:
            X: Features DataFrame
            y: Target Series

        Returns:
            self
        """
        logger.info("Fitting data balancer...")

        # Validate input
        self.validate_input(X, y)

        # Store original distribution
        self.original_distribution = self._log_distribution(y, "Original")

        # Initialize samplers
        self._initialize_samplers()

        logger.info("Data balancer fitted successfully")
        return self

    def transform(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Transform data by applying the selected balancing strategy.

        Args:
            X: Features DataFrame
            y: Target Series

        Returns:
            Tuple of (balanced_X, balanced_y)
        """
        logger.info(f"Applying {self.strategy} sampling strategy...")

        # Validate input
        self.validate_input(X, y)

        # Log original distribution
        self._log_distribution(y, "Before Balancing")

        # Apply selected strategy
        if self.strategy == 'under':
            X_balanced, y_balanced = self.apply_under_sampling(X, y)
        elif self.strategy == 'over':
            X_balanced, y_balanced = self.apply_over_sampling(X, y)
        elif self.strategy == 'combined':
            X_balanced, y_balanced = self.apply_combined_sampling(X, y)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        # Store balanced distribution
        self.balanced_distribution = self._log_distribution(y_balanced, "After Balancing")

        return X_balanced, y_balanced

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit the balancer and transform data in one step.

        Args:
            X: Features DataFrame
            y: Target Series

        Returns:
            Tuple of (balanced_X, balanced_y)
        """
        return self.fit(X, y).transform(X, y)

    def get_balancing_summary(self) -> Dict[str, Any]:
        """
        Get summary of balancing operations.

        Returns:
            Dictionary with balancing summary
        """
        return {
            "strategy": self.strategy,
            "under_sampling_ratio": self.under_sampling_ratio,
            "over_sampling_ratio": self.over_sampling_ratio,
            "use_smote": self.use_smote,
            "random_state": self.random_state,
            "original_distribution": self.original_distribution,
            "balanced_distribution": self.balanced_distribution
        }

    def visualize_distributions(self, y_original: pd.Series, y_balanced: pd.Series, save_path: Optional[str] = None):
        """
        Visualize original vs balanced class distributions.

        Args:
            y_original: Original target Series
            y_balanced: Balanced target Series
            save_path: Path to save plot (optional)
        """
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            # Original distribution
            y_original.value_counts().plot.pie(
                ax=axes[0],
                autopct='%.2f%%',
                title='Original Distribution'
            )

            # Balanced distribution
            y_balanced.value_counts().plot.pie(
                ax=axes[1],
                autopct='%.2f%%',
                title='Balanced Distribution'
            )

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Distribution plot saved to: {save_path}")

            plt.show()

        except ImportError:
            logger.warning("Matplotlib not available, skipping visualization")


def balance_churn_data(
    X: pd.DataFrame,
    y: pd.Series,
    strategy: str = 'combined',
    under_ratio: float = 0.4,
    over_ratio: Union[float, str] = 1.0,
    random_state: int = 42,
    use_smote: bool = False
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Convenience function for balancing churn data.

    Args:
        X: Features DataFrame
        y: Target Series
        strategy: Balancing strategy ('under', 'over', 'combined')
        under_ratio: Under-sampling ratio
        over_ratio: Over-sampling ratio
        random_state: Random seed
        use_smote: Whether to use SMOTE

    Returns:
        Tuple of (balanced_X, balanced_y)
    """
    balancer = DataBalancer(
        strategy=strategy,
        under_sampling_ratio=under_ratio,
        over_sampling_ratio=over_ratio,
        random_state=random_state,
        use_smote=use_smote
    )

    return balancer.fit_transform(X, y)


if __name__ == "__main__":
    # Example usage
    from data_loader import load_churn_data
    from preprocessor import preprocess_churn_data

    # Load and preprocess data
    df = load_churn_data()
    X_train, X_test, y_train, y_test = preprocess_churn_data(df)

    print(f"Original training set: {X_train.shape}")
    print(f"Original class distribution: {y_train.value_counts().to_dict()}")

    # Balance training data
    balancer = DataBalancer(strategy='combined')
    X_train_balanced, y_train_balanced = balancer.fit_transform(X_train, y_train)

    print(f"Balanced training set: {X_train_balanced.shape}")
    print(f"Balanced class distribution: {y_train_balanced.value_counts().to_dict()}")

    # Get summary
    summary = balancer.get_balancing_summary()
    print(f"Balancing summary: {summary}")
