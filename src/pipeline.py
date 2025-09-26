"""
Machine Learning Pipeline module for churn prediction analysis.

This module orchestrates the complete ML workflow:
1. Data loading and validation
2. Data preprocessing and feature engineering
3. Data balancing for class imbalance
4. Model training with baseline and optimized models
5. Model evaluation and comparison
6. Results reporting and artifact saving
"""

import logging
import json
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime
import pandas as pd
import numpy as np

from .data_loader import DataLoader
from .preprocessor import DataPreprocessor
from .balancer import DataBalancer
from .model_trainer import ModelTrainer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MLPipeline:
    """Complete machine learning pipeline for churn prediction."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        experiment_name: Optional[str] = None,
        output_dir: str = "experiments"
    ):
        """
        Initialize ML Pipeline.

        Args:
            config: Configuration dictionary for pipeline components
            experiment_name: Name for this experiment run
            output_dir: Directory to save outputs and artifacts
        """
        self.config = config or self._get_default_config()
        self.experiment_name = experiment_name or f"churn_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.output_dir = Path(output_dir)

        # Create experiment directory
        self.experiment_dir = self.output_dir / self.experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.data_loader = None
        self.preprocessor = None
        self.balancer = None
        self.model_trainer = None

        # Store pipeline state
        self.data = {}
        self.results = {}
        self.artifacts = {}

        # Pipeline execution tracking
        self.pipeline_status = {
            'data_loading': False,
            'preprocessing': False,
            'balancing': False,
            'training': False,
            'evaluation': False
        }

        logger.info(f"Initialized ML Pipeline: {self.experiment_name}")

    def _get_default_config(self) -> Dict[str, Any]:
        """
        Get default configuration for pipeline components.

        Returns:
            Default configuration dictionary
        """
        return {
            'data_loader': {
                'dataset_name': 'shrutimechlearn/churn-modelling',
                'filename': 'Churn_Modelling.csv',
                'force_download': False
            },
            'preprocessor': {
                'columns_to_drop': ['RowNumber', 'CustomerId', 'Surname'],
                'categorical_columns': ['Geography', 'Gender'],
                'numerical_columns': ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary'],
                'target_column': 'Exited',
                'test_size': 0.2,
                'random_state': 42
            },
            'balancer': {
                'strategy': 'combined',
                'under_sampling_ratio': 0.4,
                'over_sampling_ratio': 1.0,
                'use_smote': False,
                'random_state': 42
            },
            'model_trainer': {
                'random_state': 42,
                'n_jobs': -1,
                'optimize_hyperparameters': True,
                'search_type': 'random',
                'cv_folds': 5,
                'n_iter': 50,
                'scoring': 'f1'
            }
        }

    def load_data(self) -> pd.DataFrame:
        """
        Load and validate dataset.

        Returns:
            Loaded DataFrame

        Raises:
            Exception: If data loading fails
        """
        try:
            logger.info("Starting data loading...")

            # Initialize data loader
            self.data_loader = DataLoader(
                dataset_name=self.config['data_loader']['dataset_name'],
                filename=self.config['data_loader']['filename'],
                data_dir=str(self.experiment_dir / 'data')
            )

            # Load data
            df = self.data_loader.load_data(
                force_download=self.config['data_loader']['force_download']
            )

            # Validate data
            if not self.data_loader.validate_data(df):
                raise ValueError("Data validation failed")

            # Store data and info
            self.data['raw'] = df
            self.data['info'] = self.data_loader.get_data_info()

            # Update status
            self.pipeline_status['data_loading'] = True

            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df

        except Exception as e:
            logger.error(f"Data loading failed: {str(e)}")
            raise

    def preprocess_data(self, df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Preprocess data including feature engineering and train/test split.

        Args:
            df: Input DataFrame (uses loaded data if None)

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)

        Raises:
            Exception: If preprocessing fails
        """
        try:
            logger.info("Starting data preprocessing...")

            # Use loaded data if not provided
            if df is None:
                if 'raw' not in self.data:
                    raise ValueError("No data available. Load data first.")
                df = self.data['raw']

            # Initialize preprocessor
            self.preprocessor = DataPreprocessor(**self.config['preprocessor'])

            # Preprocess and split data
            X, y = self.preprocessor.preprocess_full_dataset(df)
            X_train, X_test, y_train, y_test = self.preprocessor.split_data(X, y)

            # Store processed data
            self.data.update({
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test,
                'features': self.preprocessor.get_feature_names(),
                'preprocessing_summary': self.preprocessor.get_preprocessing_summary()
            })

            # Update status
            self.pipeline_status['preprocessing'] = True

            logger.info(f"Preprocessing completed. Train: {X_train.shape}, Test: {X_test.shape}")
            return X_train, X_test, y_train, y_test

        except Exception as e:
            logger.error(f"Preprocessing failed: {str(e)}")
            raise

    def balance_data(self, X_train: Optional[pd.DataFrame] = None,
                    y_train: Optional[pd.Series] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Balance training data to handle class imbalance.

        Args:
            X_train: Training features (uses processed data if None)
            y_train: Training target (uses processed data if None)

        Returns:
            Tuple of (X_train_balanced, y_train_balanced)

        Raises:
            Exception: If balancing fails
        """
        try:
            logger.info("Starting data balancing...")

            # Use processed data if not provided
            if X_train is None or y_train is None:
                if 'X_train' not in self.data or 'y_train' not in self.data:
                    raise ValueError("No processed data available. Preprocess data first.")
                X_train = self.data['X_train']
                y_train = self.data['y_train']

            # Initialize balancer
            self.balancer = DataBalancer(**self.config['balancer'])

            # Balance data
            X_train_balanced, y_train_balanced = self.balancer.fit_transform(X_train, y_train)

            # Store balanced data
            self.data.update({
                'X_train_balanced': X_train_balanced,
                'y_train_balanced': y_train_balanced,
                'balancing_summary': self.balancer.get_balancing_summary()
            })

            # Update status
            self.pipeline_status['balancing'] = True

            logger.info(f"Balancing completed. Balanced train: {X_train_balanced.shape}")
            return X_train_balanced, y_train_balanced

        except Exception as e:
            logger.error(f"Data balancing failed: {str(e)}")
            raise

    def train_models(self, use_balanced_data: bool = True) -> Dict[str, Any]:
        """
        Train and optimize machine learning models.

        Args:
            use_balanced_data: Whether to use balanced training data

        Returns:
            Dictionary with training results

        Raises:
            Exception: If model training fails
        """
        try:
            logger.info("Starting model training...")

            # Get training data
            if use_balanced_data and 'X_train_balanced' in self.data:
                X_train = self.data['X_train_balanced']
                y_train = self.data['y_train_balanced']
                logger.info("Using balanced training data")
            elif 'X_train' in self.data:
                X_train = self.data['X_train']
                y_train = self.data['y_train']
                logger.info("Using original training data")
            else:
                raise ValueError("No training data available. Preprocess data first.")

            X_test = self.data['X_test']
            y_test = self.data['y_test']

            # Initialize model trainer
            trainer_config = self.config['model_trainer']
            self.model_trainer = ModelTrainer(
                random_state=trainer_config['random_state'],
                n_jobs=trainer_config['n_jobs']
            )

            # Train baseline models
            baseline_results = self.model_trainer.train_baseline_models(X_train, y_train, X_test, y_test)

            # Perform cross-validation
            cv_results = self.model_trainer.cross_validate_models(
                X_train, y_train,
                cv_folds=trainer_config['cv_folds'],
                scoring=trainer_config['scoring']
            )

            # Optimize hyperparameters if requested
            optimization_results = None
            optimized_results = None

            if trainer_config.get('optimize_hyperparameters', True):
                optimization_results = self.model_trainer.optimize_hyperparameters(
                    X_train, y_train,
                    search_type=trainer_config['search_type'],
                    cv_folds=trainer_config['cv_folds'],
                    n_iter=trainer_config['n_iter'],
                    scoring=trainer_config['scoring']
                )

                optimized_results = self.model_trainer.evaluate_optimized_models(X_test, y_test)

            # Store results
            training_results = {
                'baseline': baseline_results,
                'cross_validation': cv_results,
                'optimization': optimization_results,
                'optimized': optimized_results,
                'used_balanced_data': use_balanced_data
            }

            self.results['training'] = training_results

            # Update status
            self.pipeline_status['training'] = True

            logger.info("Model training completed")
            return training_results

        except Exception as e:
            logger.error(f"Model training failed: {str(e)}")
            raise

    def evaluate_models(self) -> Dict[str, Any]:
        """
        Comprehensive model evaluation and comparison.

        Returns:
            Dictionary with evaluation results

        Raises:
            Exception: If evaluation fails
        """
        try:
            logger.info("Starting model evaluation...")

            if not self.model_trainer:
                raise ValueError("No trained models available. Train models first.")

            # Get best model
            best_name, best_model, best_score = self.model_trainer.get_best_model()

            # Generate detailed report for best model
            X_test = self.data['X_test']
            y_test = self.data['y_test']

            classification_report = self.model_trainer.generate_classification_report(
                best_model, X_test, y_test, best_name
            )

            # Get all results
            all_results = self.model_trainer.get_results_summary()

            # Store evaluation results
            evaluation_results = {
                'best_model': {
                    'name': best_name,
                    'score': best_score,
                    'model': best_model
                },
                'classification_report': classification_report,
                'all_results': all_results
            }

            self.results['evaluation'] = evaluation_results

            # Update status
            self.pipeline_status['evaluation'] = True

            logger.info(f"Model evaluation completed. Best model: {best_name}")
            return evaluation_results

        except Exception as e:
            logger.error(f"Model evaluation failed: {str(e)}")
            raise

    def run_complete_pipeline(self, save_artifacts: bool = True) -> Dict[str, Any]:
        """
        Run the complete ML pipeline from data loading to evaluation.

        Args:
            save_artifacts: Whether to save pipeline artifacts

        Returns:
            Dictionary with complete pipeline results

        Raises:
            Exception: If pipeline execution fails
        """
        try:
            logger.info(f"Starting complete ML pipeline: {self.experiment_name}")

            # Step 1: Load data
            df = self.load_data()

            # Step 2: Preprocess data
            X_train, X_test, y_train, y_test = self.preprocess_data(df)

            # Step 3: Balance data
            X_train_balanced, y_train_balanced = self.balance_data(X_train, y_train)

            # Step 4: Train models
            training_results = self.train_models(use_balanced_data=True)

            # Step 5: Evaluate models
            evaluation_results = self.evaluate_models()

            # Compile complete results
            complete_results = {
                'experiment_name': self.experiment_name,
                'pipeline_status': self.pipeline_status,
                'data_info': self.data.get('info', {}),
                'preprocessing_summary': self.data.get('preprocessing_summary', {}),
                'balancing_summary': self.data.get('balancing_summary', {}),
                'training_results': training_results,
                'evaluation_results': evaluation_results,
                'config': self.config
            }

            self.results['complete'] = complete_results

            # Save artifacts if requested
            if save_artifacts:
                self.save_artifacts()

            logger.info("Complete ML pipeline finished successfully")
            return complete_results

        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}")
            raise

    def save_artifacts(self):
        """Save pipeline artifacts including models, results, and metadata."""
        try:
            logger.info("Saving pipeline artifacts...")

            artifacts_dir = self.experiment_dir / 'artifacts'
            artifacts_dir.mkdir(exist_ok=True)

            # Save configuration
            config_file = artifacts_dir / 'config.json'
            with open(config_file, 'w') as f:
                json.dump(self.config, f, indent=2, default=str)

            # Save results
            results_file = artifacts_dir / 'results.json'
            with open(results_file, 'w') as f:
                # Convert DataFrames to dict for JSON serialization
                serializable_results = self._make_json_serializable(self.results)
                json.dump(serializable_results, f, indent=2, default=str)

            # Save best model
            if self.model_trainer:
                try:
                    best_name, best_model, _ = self.model_trainer.get_best_model()
                    models_dir = artifacts_dir / 'models'
                    models_dir.mkdir(exist_ok=True)
                    self.model_trainer.save_model(best_name, best_model, str(models_dir))
                except Exception as e:
                    logger.warning(f"Could not save best model: {str(e)}")

            # Save preprocessor
            if self.preprocessor:
                preprocessor_file = artifacts_dir / 'preprocessor.pkl'
                with open(preprocessor_file, 'wb') as f:
                    pickle.dump(self.preprocessor, f)

            # Save data summaries
            if 'X_train' in self.data:
                data_summary = {
                    'train_shape': self.data['X_train'].shape,
                    'test_shape': self.data['X_test'].shape,
                    'features': self.data.get('features', []),
                    'target_distribution': self.data['y_train'].value_counts().to_dict()
                }

                if 'X_train_balanced' in self.data:
                    data_summary.update({
                        'balanced_train_shape': self.data['X_train_balanced'].shape,
                        'balanced_target_distribution': self.data['y_train_balanced'].value_counts().to_dict()
                    })

                data_summary_file = artifacts_dir / 'data_summary.json'
                with open(data_summary_file, 'w') as f:
                    json.dump(data_summary, f, indent=2, default=str)

            # Save pipeline status
            status_file = artifacts_dir / 'pipeline_status.json'
            with open(status_file, 'w') as f:
                json.dump(self.pipeline_status, f, indent=2)

            logger.info(f"Artifacts saved to: {artifacts_dir}")

        except Exception as e:
            logger.error(f"Error saving artifacts: {str(e)}")

    def _make_json_serializable(self, obj):
        """Convert complex objects to JSON serializable format."""
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(v) for v in obj]
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict('records')
        elif isinstance(obj, pd.Series):
            return obj.to_dict()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif hasattr(obj, '__dict__'):
            return str(obj)  # Convert objects to string representation
        else:
            return obj

    def load_artifacts(self, artifacts_path: str):
        """
        Load pipeline artifacts from a previous run.

        Args:
            artifacts_path: Path to artifacts directory
        """
        try:
            artifacts_path = Path(artifacts_path)

            # Load configuration
            config_file = artifacts_path / 'config.json'
            if config_file.exists():
                with open(config_file, 'r') as f:
                    self.config = json.load(f)

            # Load results
            results_file = artifacts_path / 'results.json'
            if results_file.exists():
                with open(results_file, 'r') as f:
                    self.results = json.load(f)

            # Load preprocessor
            preprocessor_file = artifacts_path / 'preprocessor.pkl'
            if preprocessor_file.exists():
                with open(preprocessor_file, 'rb') as f:
                    self.preprocessor = pickle.load(f)

            # Load pipeline status
            status_file = artifacts_path / 'pipeline_status.json'
            if status_file.exists():
                with open(status_file, 'r') as f:
                    self.pipeline_status = json.load(f)

            logger.info(f"Artifacts loaded from: {artifacts_path}")

        except Exception as e:
            logger.error(f"Error loading artifacts: {str(e)}")

    def generate_report(self, save_path: Optional[str] = None) -> str:
        """
        Generate a comprehensive experiment report.

        Args:
            save_path: Path to save the report

        Returns:
            Report as string
        """
        try:
            report_lines = [
                f"# ML Pipeline Report: {self.experiment_name}",
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "",
                "## Pipeline Configuration",
                f"- Data balancing strategy: {self.config['balancer']['strategy']}",
                f"- Test size: {self.config['preprocessor']['test_size']}",
                f"- Random state: {self.config['preprocessor']['random_state']}",
                "",
                "## Pipeline Status",
            ]

            for step, completed in self.pipeline_status.items():
                status = "✓" if completed else "✗"
                report_lines.append(f"- {step.replace('_', ' ').title()}: {status}")

            if 'data_info' in self.results.get('complete', {}):
                info = self.results['complete']['data_info']
                report_lines.extend([
                    "",
                    "## Data Information",
                    f"- Dataset shape: {info.get('shape', 'N/A')}",
                    f"- Features: {len(info.get('columns', []))}",
                    f"- Missing values: {sum(info.get('missing_values', {}).values())}",
                ])

            if 'evaluation_results' in self.results:
                eval_results = self.results['evaluation_results']
                best_model = eval_results.get('best_model', {})

                report_lines.extend([
                    "",
                    "## Model Performance",
                    f"- Best model: {best_model.get('name', 'N/A')}",
                    f"- Best F1-score: {best_model.get('score', 'N/A'):.4f}",
                ])

                if 'all_results' in eval_results and 'baseline' in eval_results['all_results']:
                    baseline_df = pd.DataFrame(eval_results['all_results']['baseline'])
                    if not baseline_df.empty and 'f1_score' in baseline_df.columns:
                        report_lines.extend([
                            "",
                            "## Baseline Model Comparison",
                        ])

                        # Sort by F1-score
                        baseline_sorted = baseline_df.sort_values('f1_score', ascending=False)

                        for _, row in baseline_sorted.iterrows():
                            report_lines.append(
                                f"- {row['model_name']}: F1={row['f1_score']:.4f}, "
                                f"Acc={row.get('accuracy', 'N/A'):.4f}"
                            )

            report = "\n".join(report_lines)

            # Save report if path provided
            if save_path:
                with open(save_path, 'w') as f:
                    f.write(report)
                logger.info(f"Report saved to: {save_path}")

            return report

        except Exception as e:
            logger.error(f"Error generating report: {str(e)}")
            return f"Error generating report: {str(e)}"

    def get_pipeline_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the pipeline execution.

        Returns:
            Dictionary with pipeline summary
        """
        summary = {
            'experiment_name': self.experiment_name,
            'pipeline_status': self.pipeline_status,
            'execution_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'config': self.config
        }

        # Add data information if available
        if 'data_info' in self.results.get('complete', {}):
            summary['data_shape'] = self.results['complete']['data_info'].get('shape')

        # Add best model information if available
        if 'evaluation_results' in self.results:
            best_model = self.results['evaluation_results'].get('best_model', {})
            summary['best_model'] = {
                'name': best_model.get('name'),
                'score': best_model.get('score')
            }

        return summary


def run_churn_prediction_pipeline(config: Optional[Dict[str, Any]] = None,
                                 experiment_name: Optional[str] = None,
                                 output_dir: str = "experiments") -> MLPipeline:
    """
    Convenience function to run complete churn prediction pipeline.

    Args:
        config: Pipeline configuration
        experiment_name: Name for experiment
        output_dir: Output directory

    Returns:
        Completed MLPipeline instance
    """
    pipeline = MLPipeline(config=config, experiment_name=experiment_name, output_dir=output_dir)
    pipeline.run_complete_pipeline()
    return pipeline


if __name__ == "__main__":
    # Example usage
    pipeline = MLPipeline(experiment_name="churn_analysis_demo")

    try:
        # Run complete pipeline
        results = pipeline.run_complete_pipeline()

        # Generate and print report
        report = pipeline.generate_report()
        print(report)

        # Print summary
        summary = pipeline.get_pipeline_summary()
        print(f"\nPipeline Summary: {summary}")

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
