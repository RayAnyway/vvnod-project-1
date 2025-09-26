"""
Model training and evaluation module for churn prediction analysis.

This module handles:
- Training multiple machine learning models
- Hyperparameter optimization using GridSearchCV and RandomizedSearchCV
- Model evaluation with comprehensive metrics
- Model comparison and selection
- Cross-validation
- Model persistence (saving/loading)
"""

import logging
import pickle
import joblib
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import PassiveAggressiveClassifier, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.base import BaseEstimator, ClassifierMixin
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Handle training and evaluation of multiple machine learning models."""

    def __init__(self, random_state: int = 42, n_jobs: int = -1):
        """
        Initialize ModelTrainer.

        Args:
            random_state: Random seed for reproducibility
            n_jobs: Number of jobs for parallel processing
        """
        self.random_state = random_state
        self.n_jobs = n_jobs

        # Initialize models
        self.models = self._initialize_models()

        # Store results
        self.results = {}
        self.best_models = {}
        self.trained_models = {}

        # Hyperparameter grids
        self.param_grids = self._get_parameter_grids()

    def _initialize_models(self) -> Dict[str, BaseEstimator]:
        """
        Initialize machine learning models.

        Returns:
            Dictionary of model instances
        """
        models = {
            'KNeighbors': KNeighborsClassifier(),
            'MLPClassifier': MLPClassifier(random_state=self.random_state, max_iter=1000),
            'DecisionTree': DecisionTreeClassifier(random_state=self.random_state),
            'GaussianNB': GaussianNB(),
            'PassiveAggressive': PassiveAggressiveClassifier(random_state=self.random_state),
            'RidgeClassifier': RidgeClassifier(random_state=self.random_state),
            'RandomForest': RandomForestClassifier(random_state=self.random_state),
            'BaggingClassifier': BaggingClassifier(random_state=self.random_state),
            'SVC': SVC(random_state=self.random_state, probability=True),
            'LogisticRegression': LogisticRegression(random_state=self.random_state, max_iter=1000)
        }

        logger.info(f"Initialized {len(models)} models")
        return models

    def _get_parameter_grids(self) -> Dict[str, Dict[str, Any]]:
        """
        Define hyperparameter grids for each model.

        Returns:
            Dictionary of parameter grids
        """
        param_grids = {
            'KNeighbors': {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'algorithm': ['auto', 'ball_tree', 'kd_tree']
            },
            'MLPClassifier': {
                'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
                'activation': ['relu', 'tanh'],
                'alpha': [0.001, 0.01, 0.1],
                'learning_rate': ['constant', 'adaptive']
            },
            'DecisionTree': {
                'max_depth': [3, 5, 7, 10, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'criterion': ['gini', 'entropy']
            },
            'GaussianNB': {
                'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]
            },
            'PassiveAggressive': {
                'C': [0.1, 1.0, 10.0],
                'loss': ['hinge', 'squared_hinge'],
                'fit_intercept': [True, False]
            },
            'RidgeClassifier': {
                'alpha': [0.1, 1.0, 10.0, 100.0],
                'fit_intercept': [True, False],
                'solver': ['auto', 'svd', 'cholesky']
            },
            'RandomForest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7, 10, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'BaggingClassifier': {
                'n_estimators': [10, 50, 100],
                'max_samples': [0.5, 0.7, 1.0],
                'max_features': [0.5, 0.7, 1.0]
            },
            'SVC': {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            },
            'LogisticRegression': {
                'C': [0.1, 1.0, 10.0],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
        }

        return param_grids

    def evaluate_model(self, model: BaseEstimator, X_test: pd.DataFrame, y_test: pd.Series,
                      model_name: str = "Model") -> Dict[str, float]:
        """
        Evaluate a trained model using multiple metrics.

        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model

        Returns:
            Dictionary with evaluation metrics
        """
        try:
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = None

            # Get prediction probabilities if available
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, 'decision_function'):
                y_pred_proba = model.decision_function(X_test)

            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, average='binary'),
                'recall': recall_score(y_test, y_pred, average='binary'),
                'f1_score': f1_score(y_test, y_pred, average='binary'),
                'model_name': model_name
            }

            # Add ROC AUC if probabilities are available
            if y_pred_proba is not None:
                metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)

            logger.info(f"Evaluated {model_name} - F1: {metrics['f1_score']:.4f}, "
                       f"Accuracy: {metrics['accuracy']:.4f}")

            return metrics

        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {str(e)}")
            return {'model_name': model_name, 'error': str(e)}

    def train_baseline_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                             X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
        """
        Train baseline models without hyperparameter tuning.

        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target

        Returns:
            DataFrame with baseline results
        """
        logger.info("Training baseline models...")

        baseline_results = []

        for model_name, model in self.models.items():
            try:
                logger.info(f"Training baseline {model_name}...")

                # Train model
                model.fit(X_train, y_train)

                # Evaluate model
                metrics = self.evaluate_model(model, X_test, y_test, model_name)
                baseline_results.append(metrics)

                # Store trained model
                self.trained_models[f"{model_name}_baseline"] = model

            except Exception as e:
                logger.error(f"Error training baseline {model_name}: {str(e)}")
                baseline_results.append({'model_name': model_name, 'error': str(e)})

        results_df = pd.DataFrame(baseline_results)
        self.results['baseline'] = results_df

        logger.info("Baseline training completed")
        return results_df

    def optimize_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series,
                                model_names: Optional[List[str]] = None,
                                search_type: str = 'grid',
                                cv_folds: int = 5,
                                n_iter: int = 50,
                                scoring: str = 'f1') -> Dict[str, Any]:
        """
        Optimize hyperparameters for selected models.

        Args:
            X_train: Training features
            y_train: Training target
            model_names: List of model names to optimize (None for all)
            search_type: 'grid' or 'random'
            cv_folds: Number of cross-validation folds
            n_iter: Number of iterations for random search
            scoring: Scoring metric for optimization

        Returns:
            Dictionary with optimization results
        """
        if model_names is None:
            model_names = list(self.models.keys())

        logger.info(f"Starting hyperparameter optimization for {len(model_names)} models...")

        optimization_results = {}

        for model_name in model_names:
            if model_name not in self.models:
                logger.warning(f"Model {model_name} not found, skipping")
                continue

            try:
                logger.info(f"Optimizing {model_name}...")

                model = self.models[model_name]
                param_grid = self.param_grids.get(model_name, {})

                if not param_grid:
                    logger.warning(f"No parameter grid defined for {model_name}, skipping")
                    continue

                # Choose search method
                if search_type == 'grid':
                    search = GridSearchCV(
                        model, param_grid, cv=cv_folds, scoring=scoring,
                        n_jobs=self.n_jobs, verbose=0
                    )
                elif search_type == 'random':
                    search = RandomizedSearchCV(
                        model, param_grid, cv=cv_folds, scoring=scoring,
                        n_iter=n_iter, n_jobs=self.n_jobs,
                        random_state=self.random_state, verbose=0
                    )
                else:
                    raise ValueError(f"Unknown search_type: {search_type}")

                # Perform search
                search.fit(X_train, y_train)

                # Store results
                optimization_results[model_name] = {
                    'best_score': search.best_score_,
                    'best_params': search.best_params_,
                    'best_estimator': search.best_estimator_,
                    'cv_results': search.cv_results_
                }

                # Store best model
                self.best_models[model_name] = search.best_estimator_

                logger.info(f"Optimization completed for {model_name} - "
                           f"Best score: {search.best_score_:.4f}")

            except Exception as e:
                logger.error(f"Error optimizing {model_name}: {str(e)}")
                optimization_results[model_name] = {'error': str(e)}

        self.results['optimization'] = optimization_results
        logger.info("Hyperparameter optimization completed")

        return optimization_results

    def evaluate_optimized_models(self, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
        """
        Evaluate optimized models.

        Args:
            X_test: Test features
            y_test: Test target

        Returns:
            DataFrame with optimized model results
        """
        if not self.best_models:
            logger.warning("No optimized models found. Run optimize_hyperparameters first.")
            return pd.DataFrame()

        logger.info("Evaluating optimized models...")

        optimized_results = []

        for model_name, model in self.best_models.items():
            try:
                metrics = self.evaluate_model(model, X_test, y_test, f"{model_name}_optimized")
                optimized_results.append(metrics)

            except Exception as e:
                logger.error(f"Error evaluating optimized {model_name}: {str(e)}")
                optimized_results.append({'model_name': f"{model_name}_optimized", 'error': str(e)})

        results_df = pd.DataFrame(optimized_results)
        self.results['optimized'] = results_df

        logger.info("Optimized model evaluation completed")
        return results_df

    def cross_validate_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                             model_names: Optional[List[str]] = None,
                             cv_folds: int = 5,
                             scoring: str = 'f1') -> pd.DataFrame:
        """
        Perform cross-validation on models.

        Args:
            X_train: Training features
            y_train: Training target
            model_names: List of model names to validate
            cv_folds: Number of cross-validation folds
            scoring: Scoring metric

        Returns:
            DataFrame with cross-validation results
        """
        if model_names is None:
            model_names = list(self.models.keys())

        logger.info(f"Starting cross-validation for {len(model_names)} models...")

        cv_results = []

        for model_name in model_names:
            if model_name not in self.models:
                continue

            try:
                model = self.models[model_name]

                # Perform cross-validation
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=cv_folds,
                    scoring=scoring, n_jobs=self.n_jobs
                )

                cv_results.append({
                    'model_name': model_name,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'cv_scores': cv_scores.tolist()
                })

                logger.info(f"CV for {model_name}: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

            except Exception as e:
                logger.error(f"Error in CV for {model_name}: {str(e)}")
                cv_results.append({'model_name': model_name, 'error': str(e)})

        results_df = pd.DataFrame(cv_results)
        self.results['cross_validation'] = results_df

        logger.info("Cross-validation completed")
        return results_df

    def get_best_model(self, metric: str = 'f1_score') -> Tuple[str, BaseEstimator, float]:
        """
        Get the best performing model based on specified metric.

        Args:
            metric: Metric to use for selection

        Returns:
            Tuple of (model_name, model, score)
        """
        if 'optimized' in self.results:
            results_df = self.results['optimized']
        elif 'baseline' in self.results:
            results_df = self.results['baseline']
        else:
            raise ValueError("No model results found. Train models first.")

        if metric not in results_df.columns:
            raise ValueError(f"Metric '{metric}' not found in results")

        # Find best model
        best_idx = results_df[metric].idxmax()
        best_row = results_df.loc[best_idx]
        best_model_name = best_row['model_name']
        best_score = best_row[metric]

        # Get the actual model
        if best_model_name in self.best_models:
            best_model = self.best_models[best_model_name]
        else:
            # Extract base name and get from trained models
            base_name = best_model_name.replace('_optimized', '').replace('_baseline', '')
            best_model = self.trained_models.get(best_model_name, self.models.get(base_name))

        logger.info(f"Best model: {best_model_name} with {metric} = {best_score:.4f}")

        return best_model_name, best_model, best_score

    def save_model(self, model_name: str, model: BaseEstimator, save_path: str):
        """
        Save trained model to disk.

        Args:
            model_name: Name of the model
            model: Trained model object
            save_path: Path to save the model
        """
        try:
            save_path = Path(save_path)
            save_path.mkdir(parents=True, exist_ok=True)

            model_file = save_path / f"{model_name}.joblib"
            joblib.dump(model, model_file)

            logger.info(f"Model {model_name} saved to {model_file}")

        except Exception as e:
            logger.error(f"Error saving model {model_name}: {str(e)}")

    def load_model(self, model_path: str) -> BaseEstimator:
        """
        Load trained model from disk.

        Args:
            model_path: Path to the saved model

        Returns:
            Loaded model object
        """
        try:
            model = joblib.load(model_path)
            logger.info(f"Model loaded from {model_path}")
            return model

        except Exception as e:
            logger.error(f"Error loading model from {model_path}: {str(e)}")
            raise

    def generate_classification_report(self, model: BaseEstimator,
                                     X_test: pd.DataFrame, y_test: pd.Series,
                                     model_name: str = "Model") -> str:
        """
        Generate detailed classification report.

        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model

        Returns:
            Classification report as string
        """
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred)

        logger.info(f"Classification report generated for {model_name}")
        return report

    def plot_model_comparison(self, metric: str = 'f1_score', save_path: Optional[str] = None):
        """
        Plot comparison of model performances.

        Args:
            metric: Metric to compare
            save_path: Path to save plot
        """
        try:
            if 'baseline' not in self.results:
                logger.warning("No baseline results found for plotting")
                return

            results_df = self.results['baseline']

            if metric not in results_df.columns:
                logger.warning(f"Metric '{metric}' not found in results")
                return

            plt.figure(figsize=(12, 8))

            # Sort by metric for better visualization
            results_sorted = results_df.sort_values(metric, ascending=True)

            plt.barh(range(len(results_sorted)), results_sorted[metric])
            plt.yticks(range(len(results_sorted)), results_sorted['model_name'])
            plt.xlabel(metric.replace('_', ' ').title())
            plt.title(f'Model Comparison - {metric.replace("_", " ").title()}')
            plt.grid(axis='x', alpha=0.3)

            # Add value labels on bars
            for i, v in enumerate(results_sorted[metric]):
                plt.text(v + 0.01, i, f'{v:.3f}', va='center')

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Model comparison plot saved to {save_path}")

            plt.show()

        except Exception as e:
            logger.error(f"Error plotting model comparison: {str(e)}")

    def get_results_summary(self) -> Dict[str, pd.DataFrame]:
        """
        Get summary of all results.

        Returns:
            Dictionary with all result DataFrames
        """
        return self.results.copy()


def train_churn_models(X_train: pd.DataFrame, y_train: pd.Series,
                      X_test: pd.DataFrame, y_test: pd.Series,
                      optimize: bool = True,
                      save_models: bool = False,
                      models_dir: str = "models") -> ModelTrainer:
    """
    Convenience function for complete model training pipeline.

    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        optimize: Whether to perform hyperparameter optimization
        save_models: Whether to save trained models
        models_dir: Directory to save models

    Returns:
        Trained ModelTrainer instance
    """
    trainer = ModelTrainer()

    # Train baseline models
    baseline_results = trainer.train_baseline_models(X_train, y_train, X_test, y_test)

    if optimize:
        # Optimize hyperparameters
        optimization_results = trainer.optimize_hyperparameters(X_train, y_train)

        # Evaluate optimized models
        optimized_results = trainer.evaluate_optimized_models(X_test, y_test)

    # Get best model
    best_name, best_model, best_score = trainer.get_best_model()

    if save_models:
        # Save best model
        trainer.save_model(best_name, best_model, models_dir)

    return trainer


if __name__ == "__main__":
    # Example usage
    from data_loader import load_churn_data
    from preprocessor import preprocess_churn_data
    from balancer import balance_churn_data

    # Load and preprocess data
    df = load_churn_data()
    X_train, X_test, y_train, y_test = preprocess_churn_data(df)

    # Balance training data
    X_train_balanced, y_train_balanced = balance_churn_data(X_train, y_train)

    # Train models
    trainer = train_churn_models(X_train_balanced, y_train_balanced, X_test, y_test)

    # Display results
    print("Baseline Results:")
    print(trainer.results['baseline'])

    if 'optimized' in trainer.results:
        print("\nOptimized Results:")
        print(trainer.results['optimized'])

    # Get best model
    best_name, best_model, best_score = trainer.get_best_model()
    print(f"\nBest Model: {best_name} with F1-Score: {best_score:.4f}")
