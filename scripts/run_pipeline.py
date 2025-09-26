#!/usr/bin/env python3
"""
Main pipeline script for churn prediction analysis.

This script provides a command-line interface to run the complete ML pipeline
including data loading, preprocessing, balancing, model training, and evaluation.

Usage:
    python scripts/run_pipeline.py --experiment-name my_experiment
    python scripts/run_pipeline.py --config config.json
    python scripts/run_pipeline.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import traceback
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from pipeline import MLPipeline, run_churn_prediction_pipeline
from data_loader import DataLoader
from preprocessor import DataPreprocessor
from balancer import DataBalancer
from model_trainer import ModelTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def load_config_from_file(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from JSON file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
        json.JSONDecodeError: If config file is invalid JSON
    """
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except FileNotFoundError:
        logger.error(f"Configuration file not found: {config_path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in configuration file: {e}")
        raise


def create_default_config() -> Dict[str, Any]:
    """
    Create default configuration for the pipeline.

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
            'numerical_columns': [
                'CreditScore', 'Age', 'Tenure', 'Balance',
                'NumOfProducts', 'EstimatedSalary'
            ],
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


def save_config_template(output_path: str):
    """
    Save a configuration template to file.

    Args:
        output_path: Path where to save the template
    """
    config = create_default_config()

    try:
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f"Configuration template saved to {output_path}")
        print(f"Configuration template saved to: {output_path}")
        print("You can modify this file and use it with --config option")
    except Exception as e:
        logger.error(f"Error saving configuration template: {e}")
        raise


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration dictionary.

    Args:
        config: Configuration to validate

    Returns:
        True if valid, False otherwise
    """
    required_sections = ['data_loader', 'preprocessor', 'balancer', 'model_trainer']

    for section in required_sections:
        if section not in config:
            logger.error(f"Missing required configuration section: {section}")
            return False

    # Validate specific parameters
    if config['preprocessor']['test_size'] <= 0 or config['preprocessor']['test_size'] >= 1:
        logger.error("test_size must be between 0 and 1")
        return False

    if config['balancer']['strategy'] not in ['under', 'over', 'combined']:
        logger.error("balancer strategy must be 'under', 'over', or 'combined'")
        return False

    if config['model_trainer']['search_type'] not in ['grid', 'random']:
        logger.error("search_type must be 'grid' or 'random'")
        return False

    logger.info("Configuration validation passed")
    return True


def setup_experiment_directory(experiment_name: str, output_dir: str) -> Path:
    """
    Set up experiment directory structure.

    Args:
        experiment_name: Name of the experiment
        output_dir: Base output directory

    Returns:
        Path to experiment directory
    """
    exp_dir = Path(output_dir) / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    (exp_dir / 'artifacts').mkdir(exist_ok=True)
    (exp_dir / 'models').mkdir(exist_ok=True)
    (exp_dir / 'reports').mkdir(exist_ok=True)
    (exp_dir / 'logs').mkdir(exist_ok=True)

    logger.info(f"Experiment directory set up: {exp_dir}")
    return exp_dir


def run_quick_validation(config: Dict[str, Any]) -> bool:
    """
    Run quick validation of the pipeline setup.

    Args:
        config: Pipeline configuration

    Returns:
        True if validation passes, False otherwise
    """
    try:
        logger.info("Running quick validation...")

        # Test data loader initialization
        data_loader = DataLoader(
            dataset_name=config['data_loader']['dataset_name'],
            filename=config['data_loader']['filename']
        )
        logger.info("✓ Data loader initialized successfully")

        # Test preprocessor initialization
        preprocessor = DataPreprocessor(**config['preprocessor'])
        logger.info("✓ Preprocessor initialized successfully")

        # Test balancer initialization
        balancer = DataBalancer(**config['balancer'])
        logger.info("✓ Balancer initialized successfully")

        # Test model trainer initialization
        trainer = ModelTrainer(
            random_state=config['model_trainer']['random_state'],
            n_jobs=config['model_trainer']['n_jobs']
        )
        logger.info("✓ Model trainer initialized successfully")

        logger.info("Quick validation completed successfully")
        return True

    except Exception as e:
        logger.error(f"Quick validation failed: {e}")
        return False


def print_pipeline_summary(pipeline: MLPipeline):
    """
    Print a summary of the pipeline execution.

    Args:
        pipeline: Completed MLPipeline instance
    """
    summary = pipeline.get_pipeline_summary()

    print("\n" + "="*60)
    print("PIPELINE EXECUTION SUMMARY")
    print("="*60)
    print(f"Experiment Name: {summary['experiment_name']}")
    print(f"Execution Time: {summary['execution_time']}")

    print("\nPipeline Steps:")
    for step, completed in summary['pipeline_status'].items():
        status = "✓" if completed else "✗"
        print(f"  {status} {step.replace('_', ' ').title()}")

    if 'data_shape' in summary:
        print(f"\nDataset Shape: {summary['data_shape']}")

    if 'best_model' in summary:
        best = summary['best_model']
        print(f"\nBest Model: {best['name']}")
        if best['score']:
            print(f"F1-Score: {best['score']:.4f}")

    print("="*60)


def main():
    """Main function to run the ML pipeline."""
    parser = argparse.ArgumentParser(
        description="Run churn prediction ML pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default configuration
  python scripts/run_pipeline.py

  # Run with custom experiment name
  python scripts/run_pipeline.py --experiment-name my_experiment

  # Run with custom configuration
  python scripts/run_pipeline.py --config my_config.json

  # Generate configuration template
  python scripts/run_pipeline.py --create-config-template config_template.json

  # Run quick validation only
  python scripts/run_pipeline.py --validate-only

  # Run without hyperparameter optimization (faster)
  python scripts/run_pipeline.py --no-optimization
        """
    )

    parser.add_argument(
        '--experiment-name',
        type=str,
        default=None,
        help='Name for the experiment (auto-generated if not provided)'
    )

    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to configuration JSON file'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='experiments',
        help='Output directory for experiments (default: experiments)'
    )

    parser.add_argument(
        '--create-config-template',
        type=str,
        default=None,
        help='Create a configuration template file and exit'
    )

    parser.add_argument(
        '--validate-only',
        action='store_true',
        help='Run validation only without executing the pipeline'
    )

    parser.add_argument(
        '--no-optimization',
        action='store_true',
        help='Skip hyperparameter optimization (faster execution)'
    )

    parser.add_argument(
        '--no-balancing',
        action='store_true',
        help='Skip data balancing step'
    )

    parser.add_argument(
        '--save-artifacts',
        action='store_true',
        default=True,
        help='Save pipeline artifacts (default: True)'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    args = parser.parse_args()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Handle config template creation
        if args.create_config_template:
            save_config_template(args.create_config_template)
            return 0

        # Load or create configuration
        if args.config:
            logger.info(f"Loading configuration from: {args.config}")
            config = load_config_from_file(args.config)
        else:
            logger.info("Using default configuration")
            config = create_default_config()

        # Apply command line overrides
        if args.no_optimization:
            config['model_trainer']['optimize_hyperparameters'] = False
            logger.info("Hyperparameter optimization disabled")

        # Validate configuration
        if not validate_config(config):
            logger.error("Configuration validation failed")
            return 1

        # Run validation if requested
        if not run_quick_validation(config):
            logger.error("Quick validation failed")
            return 1

        # Exit if validation only
        if args.validate_only:
            logger.info("Validation completed successfully")
            return 0

        # Generate experiment name if not provided
        if not args.experiment_name:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            args.experiment_name = f"churn_experiment_{timestamp}"

        # Set up experiment directory
        exp_dir = setup_experiment_directory(args.experiment_name, args.output_dir)

        # Save configuration to experiment directory
        config_file = exp_dir / 'config.json'
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)

        logger.info(f"Starting ML pipeline experiment: {args.experiment_name}")
        print(f"Experiment: {args.experiment_name}")
        print(f"Output directory: {exp_dir}")

        # Create and run pipeline
        pipeline = MLPipeline(
            config=config,
            experiment_name=args.experiment_name,
            output_dir=args.output_dir
        )

        # Execute pipeline steps
        logger.info("Executing complete ML pipeline...")

        results = pipeline.run_complete_pipeline(save_artifacts=args.save_artifacts)

        # Generate and save report
        report_file = exp_dir / 'reports' / 'pipeline_report.md'
        report = pipeline.generate_report(save_path=str(report_file))

        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)

        # Print summary
        print_pipeline_summary(pipeline)

        print(f"\nResults saved to: {exp_dir}")
        print(f"Report saved to: {report_file}")

        # Print report
        if not args.verbose:
            print("\nPipeline Report:")
            print("-" * 40)
            print(report)

        logger.info("Pipeline execution completed successfully")
        return 0

    except KeyboardInterrupt:
        logger.warning("Pipeline execution interrupted by user")
        print("\nPipeline execution interrupted by user")
        return 1

    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        logger.debug(f"Full traceback:\n{traceback.format_exc()}")
        print(f"\nPipeline execution failed: {e}")

        if args.verbose:
            print(f"Full traceback:\n{traceback.format_exc()}")

        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
