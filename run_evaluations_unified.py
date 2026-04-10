"""
Unified Evaluation Script for Multiple Datasets

This script provides a common interface to evaluate recommender models on:
1. Custom dataset (from your database)
2. MIND dataset (Microsoft News Dataset)
3. MovieLens dataset (Movie Recommendations)

All datasets are transformed to a common format and evaluated using the same metrics.
"""
# CRITICAL: Set environment variables BEFORE any imports to prevent TensorFlow CUDA segfault
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_ALLOC_CONF"] = "max_split_size_mb:1024"

DEFAULT_METHODS = ['random', 'tfidf', 'llm']

import gc
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, Dict, Any
import pandas as pd
import numpy as np
import torch
from dotenv import load_dotenv
from scipy import stats

# Setup paths
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Load .env but don't override our CUDA settings
load_dotenv(project_root / '.env', override=False)

# Import evaluation modules
from src.news_recommender_core_1_1.mind_dataset_loader import MINDDatasetLoader
from src.news_recommender_core_1_1.movielens_dataset_loader import MovieLensDatasetLoader

# Configure logging with both console and file output
# File logging ensures we have a record even if the process crashes
def setup_logging():
    """Setup logging to both console and timestamped file with immediate flush"""
    log_dir = Path('./logs')
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f'evaluation_run_{timestamp}.log'
    
    # Create formatters
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # File handler with immediate flush (unbuffered)
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    # Root logger setup
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    
    # Force immediate write to file
    class FlushFileHandler(logging.FileHandler):
        def emit(self, record):
            super().emit(record)
            self.flush()
    
    # Replace with flush handler
    root_logger.removeHandler(file_handler)
    flush_handler = FlushFileHandler(log_file, mode='w')
    flush_handler.setLevel(logging.INFO)
    flush_handler.setFormatter(formatter)
    root_logger.addHandler(flush_handler)
    
    return log_file

# Setup logging immediately
LOG_FILE = setup_logging()
logger = logging.getLogger(__name__)
logger.info(f"📁 Logging to: {LOG_FILE}")


class UnifiedDatasetEvaluator:
    """
    Unified interface for evaluating recommender models across different datasets
    """
    
    def __init__(self):
        """Initialize the unified evaluator"""
        # Disabled to prevent TensorFlow/CUDA segfault on systems without proper GPU setup
        # self.setup_tensorflow_gpu()

    @staticmethod
    def setup_tensorflow_gpu():
        """Configure TensorFlow GPU memory settings"""
        try:
            import tensorflow as tf
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                tf.config.set_visible_devices(gpus[0], 'GPU')
                tf.config.experimental.set_memory_growth(gpus[0], True)
                logger.info(f"GPU configured: {gpus[0]}")
        except Exception as e:
            logger.warning(f"GPU configuration failed: {e}")
    
    def load_custom_dataset(
        self,
        min_interactions: int = 5,
        num_users: Optional[int] = None,
        max_interactions: int = 200,
        interaction_coefficients: Tuple[float, float, float] = (2.0, 1.0, -2.0)
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load your custom dataset from database
        
        Args:
            min_interactions: Minimum interactions per user
            num_users: Limit to N users (for testing)
            
        Returns:
            (interactions_df, articles_df)
            :param max_interactions:
        """
        logger.info("Loading custom dataset from database...")
        
        # Define interaction strengths
        like_coeff, view_coeff, dislike_coeff = interaction_coefficients
        event_type_strength = {'LIKE': like_coeff, 'VIEW': view_coeff, 'DISLIKE': dislike_coeff}

        # Load interactions
        from src.news_recommender_core_1_1.user_interactions import load_user_interaction
        logging.info("Loading user interactions...")

        interactions_df_thumbs, interactions_df_likes, interactions_df_dislikes, interactions_df_views = load_user_interaction()
        logging.info(interactions_df_thumbs)
        logging.info(interactions_df_likes)
        logging.info(interactions_df_dislikes)
        logging.info(interactions_df_views)
        # Add explicit type conversion and error handling
        try:
            # Ensure consistent dtypes before concat
            interactions_df_likes = interactions_df_likes.copy()
            interactions_df_dislikes = interactions_df_dislikes.copy()
            interactions_df_views = interactions_df_views.copy()

            # Combine all interaction types
            interactions_df = pd.concat([interactions_df_likes, interactions_df_dislikes, interactions_df_views], ignore_index=True)
            interactions_df['recommendation_strength'] = interactions_df['interaction_type'].map(event_type_strength)

            # Filter users by interaction count (matching builder_pattern.py logic)
            user_interaction_counts = interactions_df.groupby('user_id').size()
            valid_users = user_interaction_counts[
                (user_interaction_counts >= min_interactions) &
                (user_interaction_counts <= max_interactions)  # Set max threshold (was 70 in builder)
                ].index
            interactions_df = interactions_df[interactions_df['user_id'].isin(valid_users)]

            logger.info(f"After filtering: {interactions_df['user_id'].nunique()} users, "
                        f"{len(interactions_df)} interactions")
        except Exception as e:
            logger.error(f"Failed to combine interactions: {e}")
            raise
        
        # Sample users if requested
        if num_users:
            import random
            user_sample = random.sample(
                interactions_df['user_id'].unique().tolist(),
                min(num_users, len(interactions_df['user_id'].unique()))
            )
            interactions_df = interactions_df[interactions_df['user_id'].isin(user_sample)]
        
        # Load articles
        from src.news_recommender_core_1_1.database import load_posts_df

        articles_df = load_posts_df()
        
        logger.info(f"Custom dataset loaded: {len(interactions_df)} interactions, "
                   f"{interactions_df['user_id'].nunique()} users, "
                   f"{len(articles_df)} articles")
        
        return interactions_df, articles_df
    
    def load_mind_dataset(
        self,
        dataset_size: str = 'small',
        split: str = 'train',
        include_impressions: bool = False,
        min_interactions: int = 5,
        interaction_coefficients: Tuple[float, float, float] = (2.0, 1.0, -2.0)
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load MIND dataset
        
        Args:
            dataset_size: 'small' or 'large'
            split: 'train' or 'dev'
            include_impressions: Include non-clicked impressions as VIEW
            min_interactions: Minimum interactions per user
            
        Returns:
            (interactions_df, articles_df)
        """
        logger.info(f"Loading MIND dataset ({dataset_size}/{split})...")
        
        loader = MINDDatasetLoader(data_dir='./data/mind')
        interactions_df, articles_df = loader.load_and_transform(
            dataset_size=dataset_size,
            split=split,
            include_impressions=include_impressions,
            min_user_interactions=min_interactions,
            interaction_coefficients=interaction_coefficients
        )
        
        return interactions_df, articles_df
    
    def load_movielens_dataset(
        self,
        dataset_size: str = '100k',
        rating_threshold: float = 3.5,
        min_interactions: int = 5
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load MovieLens dataset
        
        Args:
            dataset_size: '100k', '1m', '10m', '25m', or 'latest-small'
            rating_threshold: Ratings >= this are LIKE, < this are DISLIKE
            min_interactions: Minimum interactions per user
            
        Returns:
            (interactions_df, articles_df)
        """
        logger.info(f"Loading MovieLens dataset ({dataset_size})...")
        
        loader = MovieLensDatasetLoader(data_dir='./data/movielens')
        interactions_df, articles_df = loader.load_and_transform(
            dataset_size=dataset_size,
            rating_threshold=rating_threshold,
            min_user_interactions=min_interactions
        )
        
        return interactions_df, articles_df
    
    def _apply_interaction_coefficients(
        self,
        interactions_df: pd.DataFrame,
        interaction_coefficients: Tuple[float, float, float]
    ) -> None:
        """Recompute recommendation_strength for cached interactions."""
        if interactions_df is None or 'interaction_type' not in interactions_df.columns:
            return

        like_coeff, view_coeff, dislike_coeff = interaction_coefficients
        weight_map = {'LIKE': like_coeff, 'VIEW': view_coeff, 'DISLIKE': dislike_coeff}
        fallback = interactions_df['recommendation_strength'] if 'recommendation_strength' in interactions_df.columns else 0.0
        interactions_df['recommendation_strength'] = (
            interactions_df['interaction_type'].map(weight_map).fillna(fallback)
        )
    
    def evaluate_on_dataset(
        self,
        interactions_df: pd.DataFrame,
        articles_df: pd.DataFrame,
        dataset_name: str,
        methods: list = None,  # e.g., ['random', 'tfidf', 'llm', 'neural_cf']
        llm_model_name: str = 'all-MiniLM-L6-v2',
        n_splits: int = 5,
        test_size: float = 0.2,
        random_state: int = 42,
        count_views_as_positive: bool = False,
        enable_per_user_eval: bool = False,
        interaction_coefficients: Tuple[float, float, float] = (2.0, 1.0, -2.0),
        cold_start_simulation: bool = False
    ) -> pd.DataFrame:
        """
        Run evaluation on a dataset

        Args:
            interactions_df: User-item interactions
            articles_df: Article metadata
            dataset_name: Name for logging/results
            methods: List of methods to evaluate, e.g., ['random', 'tfidf', 'llm', 'neural_cf']
            llm_model_name: Sentence transformer model name
            n_splits: Number of cross-validation folds
            test_size: Test set proportion
            random_state: Random seed

        Returns:
            DataFrame with evaluation metrics
        """
        if methods is None:
            methods = DEFAULT_METHODS

        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating on: {dataset_name}")
        logger.info(f"{'='*60}\n")

        # Check if cross-validation is requested
        if n_splits > 1:
            logger.info(f"Running {n_splits}-fold cross-validation for statistical confidence")
            fold_results = []

            for fold in range(n_splits):
                logger.info(f"\n--- Fold {fold + 1}/{n_splits} ---")
                fold_seed = random_state + fold  # Different seed for each fold

                # Run single fold evaluation
                fold_metrics, _ = self._evaluate_single_fold(
                    interactions_df=interactions_df,
                    articles_df=articles_df,
                    dataset_name=f"{dataset_name}_fold{fold+1}",
                    methods=methods,
                    llm_model_name=llm_model_name,
                    test_size=test_size,
                    random_state=fold_seed,
                    count_views_as_positive=count_views_as_positive,
                    collect_per_user_scores=False,  # Don't collect for CV folds
                    interaction_coefficients=interaction_coefficients
                )
                fold_results.append(fold_metrics)

            # Aggregate results across folds
            logger.info(f"\n📊 Aggregating results across {n_splits} folds...")
            return self._aggregate_cv_results(fold_results, dataset_name, interactions_df, articles_df, llm_model_name)
        else:
            # Single split evaluation (original behavior)
            metrics_df, per_user_scores = self._evaluate_single_fold(
                interactions_df=interactions_df,
                articles_df=articles_df,
                dataset_name=dataset_name,
                methods=methods,
                llm_model_name=llm_model_name,
                test_size=test_size,
                random_state=random_state,
                count_views_as_positive=count_views_as_positive,
                collect_per_user_scores=enable_per_user_eval,  # Only collect if explicitly enabled
                interaction_coefficients=interaction_coefficients,
                cold_start_simulation=cold_start_simulation
            )
            
            # Store per-user scores for later Wilcoxon tests
            if enable_per_user_eval:
                if not hasattr(self, '_per_user_scores'):
                    self._per_user_scores = {}
                if per_user_scores:
                    self._per_user_scores[dataset_name] = per_user_scores
                    logger.info(f"✓ Per-user NDCG@20 scores collected for {dataset_name}")
                else:
                    logger.warning(f"⚠ Per-user scores not available for {dataset_name}. Check ModelEvaluator implementation.")
            
            return metrics_df
    
    def _evaluate_single_fold(
        self,
        interactions_df: pd.DataFrame,
        articles_df: pd.DataFrame,
        dataset_name: str,
        methods: list,
        llm_model_name: str,
        test_size: float,
        random_state: int,
        count_views_as_positive: bool = False,
        collect_per_user_scores: bool = False,
        interaction_coefficients: Tuple[float, float, float] = (2.0, 1.0, -2.0),
        cold_start_simulation: bool = False
    ) -> Tuple[pd.DataFrame, Optional[Dict]]:
        """Run evaluation on a single fold
        
        Returns:
            Tuple of (metrics_df, per_user_scores_dict) where per_user_scores_dict is None if not collected
        """
        from sklearn.model_selection import train_test_split
        
        # Split each user's interactions into train/test
        # This ensures all users have training data for profile building
        train_data_list = []
        test_data_list = []
        
        # Check for timestamp column (for temporal ordering)
        timestamp_col = None
        for col in ['timestamp', 'time', 'created_at', 'interaction_time']:
            if col in interactions_df.columns:
                timestamp_col = col
                logger.info(f"✓ Found timestamp column: '{col}' - Using TEMPORAL split (chronological)")
                break
        
        if timestamp_col is None:
            logger.warning("⚠️  No timestamp column found. Using RANDOM split (not recommended for production evaluation)")
            logger.warning("   Consider adding timestamps to your dataset for more realistic evaluation.")
            raise ValueError("No timestamp column, if you want to continue anyways, then comment the raising of exceptions and start again.")

        # OPTIMIZED: Use groupby instead of filtering in loop (100x faster for large datasets)
        logger.info(f"Processing {interactions_df['user_id'].nunique()} users for train/test split...")
        
        for user_id, user_interactions in interactions_df.groupby('user_id', sort=False):
            # If user has only 1 interaction, put it in the train set so we do not loose data, but we do not want this in evaluation dataset
            if len(user_interactions) == 1:
                train_data_list.append(user_interactions)
                continue
            
            # Split this user's interactions
            if timestamp_col:
                # TEMPORAL SPLIT: Train on earliest interactions, test on latest to simulate more closely the real usage of the recommender systems
                user_interactions_sorted = user_interactions.sort_values(timestamp_col)
                split_idx = int(len(user_interactions_sorted) * (1 - test_size))
                user_train = user_interactions_sorted.iloc[:split_idx]
                user_test = user_interactions_sorted.iloc[split_idx:]
            else:
                # RANDOM SPLIT: Fallback for datasets without timestamps
                logging.warning("No timestamp column found. Using RANDOM split, not temporal split!")
                user_train, user_test = train_test_split(
                    user_interactions,
                    test_size=test_size,
                    random_state=random_state
                )
            
            train_data_list.append(user_train)
            test_data_list.append(user_test)
        
        train_data = pd.concat(train_data_list, ignore_index=True) if train_data_list else pd.DataFrame()
        test_data = pd.concat(test_data_list, ignore_index=True) if test_data_list else pd.DataFrame()
        
        logger.info(f"Split: {len(interactions_df['user_id'].unique())} users")
        logger.info(f"Train interactions: {len(train_data)}, Test interactions: {len(test_data)}")
        
        # Index for faster lookup
        interactions_full_indexed = interactions_df.set_index('user_id')
        interactions_train_indexed = train_data.set_index('user_id')
        interactions_test_indexed = test_data.set_index('user_id')
        
        # Create evaluator
        from src.news_recommender_core_1_1.user_interactions import ModelEvaluator

        model_evaluator = ModelEvaluator(
            interactions_full_indexed_df=interactions_full_indexed,
            interactions_train_indexed_df=interactions_train_indexed,
            interactions_test_indexed_df=interactions_test_indexed,
            interactions_validation_indexed_df=None,
            articles_df=articles_df
        )
        
        # Run evaluation
        try:
            from src.news_recommender_core_1_1.user_interactions import evaluate_models_on_fold

            metrics_df = evaluate_models_on_fold(
                model_evaluator=model_evaluator,
                train_data=train_data,
                test_data_indexed=interactions_test_indexed,
                articles_df=articles_df,
                fold_name=dataset_name,
                methods=methods,
                llm_model_name=llm_model_name,
                using_translated_texts=False,  # MIND is already in English
                count_views_as_positive=count_views_as_positive,
                dataset_name=dataset_name  # Pass dataset_name for external dataset detection
            )

            # Add dataset name to results
            metrics_df['dataset'] = dataset_name

            # Rename metrics to have _mean suffix (to match CV aggregation format)
            metric_cols = [col for col in metrics_df.columns if '@' in col]
            rename_dict = {col: f'{col}_mean' for col in metric_cols}
            metrics_df = metrics_df.rename(columns=rename_dict)

            # Add LLM model name
            metrics_df['llm_model_relevant_only_for_some_fields'] = llm_model_name

            # Transform model_name to include LLM model name for LLM-based models
            for idx, row in metrics_df.iterrows():
                model_name = row['model_name']
                if 'LM_CB' in model_name or 'Hybrid_LLM' in model_name:
                    # Format: "llm_model_name (method_type)"
                    metrics_df.at[idx, 'model_name'] = f"{llm_model_name} ({model_name})"

            # Get model metadata (embedding_dimensions, max_tokens)
            for idx, row in metrics_df.iterrows():
                metadata = self._get_model_metadata(row['model_name'], llm_model_name)
                metrics_df.at[idx, 'embedding_dimensions'] = metadata['embedding_dimensions']
                metrics_df.at[idx, 'max_tokens'] = metadata['max_tokens']

            # Calculate average_of_metrics (average of recall@20_mean, precision@20_mean, ndcg@20_mean)
            if 'recall@20_mean' in metrics_df.columns and 'precision@20_mean' in metrics_df.columns and 'ndcg@20_mean' in metrics_df.columns:
                metrics_df['average_of_metrics'] = (
                    metrics_df['recall@20_mean'] + 
                    metrics_df['precision@20_mean'] + 
                    metrics_df['ndcg@20_mean']
                ) / 3

            # Add dataset statistics
            item_col = 'post_id' if 'post_id' in articles_df.columns else 'article_id'
            metrics_df['num_users'] = interactions_df['user_id'].nunique()
            metrics_df['num_items'] = articles_df[item_col].nunique()
            metrics_df['num_interactions'] = len(interactions_df)
            metrics_df['avg_interactions_per_user'] = len(interactions_df) / interactions_df['user_id'].nunique()
            metrics_df['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            metrics_df['n_folds'] = 1  # Single fold
            metrics_df['like_coeff'] = interaction_coefficients[0]
            metrics_df['view_coeff'] = interaction_coefficients[1]
            metrics_df['dislike_coeff'] = interaction_coefficients[2]

            # Rename columns: replace @ with _at_ for cleaner CSV format
            column_rename = {}
            for col in metrics_df.columns:
                if '@' in col:
                    column_rename[col] = col.replace('@', '_at_')
            if column_rename:
                metrics_df = metrics_df.rename(columns=column_rename)

            # Reorder columns for better readability in CSV
            ordered_cols = [
                'fold',
                'dataset',
                'model_name',
                'llm_model_relevant_only_for_some_fields',
                'recall_at_5_mean',
                'recall_at_10_mean',
                'recall_at_20_mean',
                'precision_at_5_mean',
                'precision_at_10_mean',
                'precision_at_20_mean',
                'ndcg_at_5_mean',
                'ndcg_at_10_mean',
                'ndcg_at_20_mean',
                'average_of_metrics',
                'embedding_dimensions',
                'max_tokens',
                'num_users',
                'num_items',
                'num_interactions',
                'avg_interactions_per_user',
                'n_folds',
                'timestamp'
            ]

            # Add any columns that exist but weren't specified (with _std variants)
            existing_cols = []
            for col in ordered_cols:
                if col in metrics_df.columns:
                    existing_cols.append(col)
                # Also check for _std columns
                if f'{col}_std' in metrics_df.columns:
                    existing_cols.append(f'{col}_std')

            # Add remaining columns not in ordered list
            for col in metrics_df.columns:
                if col not in existing_cols:
                    existing_cols.append(col)

            metrics_df = metrics_df[existing_cols]

            logger.info(f"\n=== Results for {dataset_name} ===")
            logger.info(f"\n{metrics_df.to_string()}")

            # Cold-start simulation: evaluate separately for each interaction bucket
            if cold_start_simulation:
                logger.info("\n" + "="*80)
                logger.info("COLD-START SIMULATION: Performance vs. Interaction Count")
                logger.info("="*80)
                
                cold_start_results = self._run_cold_start_simulation(
                    train_data=train_data,
                    test_data=test_data,
                    articles_df=articles_df,
                    dataset_name=dataset_name,
                    methods=methods,
                    llm_model_name=llm_model_name,
                    count_views_as_positive=count_views_as_positive,
                    interaction_coefficients=interaction_coefficients
                )
                
                # Store cold-start results for later saving
                if not hasattr(self, '_cold_start_results'):
                    self._cold_start_results = {}
                self._cold_start_results[dataset_name] = cold_start_results

            # Collect per-user scores if requested
            per_user_scores = None
            if collect_per_user_scores:
                per_user_scores = self._extract_per_user_scores(metrics_df, model_evaluator)
            
            return metrics_df, per_user_scores
            
        except Exception as e:
            logger.error(f"Error evaluating {dataset_name}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return pd.DataFrame(), None

    def _extract_per_user_scores(self, metrics_df: pd.DataFrame, model_evaluator) -> Dict[str, np.ndarray]:
        """
        Extract per-user NDCG@20 scores from the model evaluator's last evaluation.

        Note: This requires the ModelEvaluator to store per-user scores, which may need
        to be implemented in the evaluate_model method.

        Returns:
            Dict mapping model_name -> array of per-user NDCG@20 scores
        """
        per_user_scores = {}

        # Check if model_evaluator has per-user scores stored
        if not hasattr(model_evaluator, 'last_per_user_scores'):
            logger.warning("ModelEvaluator does not store per-user scores. Wilcoxon tests will be skipped.")
            logger.warning("To enable per-user testing, modify ModelEvaluator.evaluate_model to store per-user NDCG@20 scores.")
            return per_user_scores

        # Map raw model names (LM_CB, TF-IDF_CB) to full names from metrics_df
        raw_scores = model_evaluator.last_per_user_scores

        # Create mapping from model_name in metrics_df to raw model name
        for full_model_name in metrics_df['model_name'].unique():
            # Extract the base model type (e.g., "LM_CB" from "intfloat/... (LM_CB)")
            if '(' in full_model_name and ')' in full_model_name:
                # Extract text between parentheses
                base_name = full_model_name.split('(')[-1].split(')')[0]
            else:
                base_name = full_model_name

            # Check if this base name exists in raw scores
            if base_name in raw_scores:
                per_user_scores[full_model_name] = raw_scores[base_name]
                logger.debug(f"Mapped '{base_name}' -> '{full_model_name}' ({len(raw_scores[base_name])} scores)")
            elif full_model_name in raw_scores:
                # Direct match
                per_user_scores[full_model_name] = raw_scores[full_model_name]
                logger.debug(f"Direct match '{full_model_name}' ({len(raw_scores[full_model_name])} scores)")

        if not per_user_scores:
            logger.warning(f"Could not map any model names. Raw keys: {list(raw_scores.keys())}, Metrics keys: {list(metrics_df['model_name'].unique())}")

        return per_user_scores

    def _run_cold_start_simulation(
        self,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        articles_df: pd.DataFrame,
        dataset_name: str,
        methods: list,
        llm_model_name: str,
        count_views_as_positive: bool,
        interaction_coefficients: Tuple[float, float, float]
    ) -> pd.DataFrame:
        """Run cold-start simulation by evaluating performance on progressively larger user samples.
        
        Samples the coldest N users (those with fewest interactions) to measure how performance
        scales with the number of cold-start users evaluated.
        """
        
        # Define user count buckets (sample the N coldest users)
        user_counts = [10, 20, 50, 100, 200, 500, 750]
        
        # Count training interactions per user and sort by interaction count (ascending)
        train_counts = train_data.groupby('user_id').size().sort_values()
        
        all_bucket_results = []
        
        for n_users in user_counts:
            # Sample the N coldest users (those with fewest interactions)
            if n_users > len(train_counts):
                logger.info(f"  Coldest {n_users} users: only {len(train_counts)} users available - skipping")
                continue
            
            users_in_bucket = train_counts.head(n_users).index
            
            # Subset train and test data to only these users
            bucket_train = train_data[train_data['user_id'].isin(users_in_bucket)]
            bucket_test = test_data[test_data['user_id'].isin(users_in_bucket)]
            
            # Filter test to users who also have test data
            users_with_test = bucket_test['user_id'].unique()
            bucket_train = bucket_train[bucket_train['user_id'].isin(users_with_test)]
            
            if len(users_with_test) == 0:
                logger.info(f"  Coldest {n_users} users: 0 with test data - skipping")
                continue
            
            # Get interaction count range for these users
            user_interaction_counts = train_counts[train_counts.index.isin(users_with_test)]
            min_interactions = int(user_interaction_counts.min())
            max_interactions = int(user_interaction_counts.max())
            
            logger.info(f"  Coldest {n_users} users: {len(users_with_test)} with test data (interaction range: {min_interactions}-{max_interactions})")
            
            # Create ModelEvaluator for this bucket
            from src.news_recommender_core_1_1.user_interactions import ModelEvaluator, evaluate_models_on_fold
            
            # Index data for evaluator
            bucket_full = pd.concat([bucket_train, bucket_test], ignore_index=True)
            bucket_full_indexed = bucket_full.set_index('user_id')
            bucket_train_indexed = bucket_train.set_index('user_id')
            bucket_test_indexed = bucket_test.set_index('user_id')
            
            bucket_evaluator = ModelEvaluator(
                interactions_full_indexed_df=bucket_full_indexed,
                interactions_train_indexed_df=bucket_train_indexed,
                interactions_test_indexed_df=bucket_test_indexed,
                interactions_validation_indexed_df=None,
                articles_df=articles_df
            )
            
            # Evaluate on this bucket
            bucket_name = f"coldest_{n_users}"
            bucket_metrics = evaluate_models_on_fold(
                model_evaluator=bucket_evaluator,
                train_data=bucket_train,
                test_data_indexed=bucket_test,
                articles_df=articles_df,
                fold_name=f"{dataset_name}_{bucket_name}",
                methods=methods,
                llm_model_name=llm_model_name,
                using_translated_texts=False,
                count_views_as_positive=count_views_as_positive,
                dataset_name=dataset_name
            )
            
            # Include LLM model identifier for relevant rows, mirroring main metrics output
            for idx, row in bucket_metrics.iterrows():
                model_name = row.get('model_name', '')
                if isinstance(model_name, str) and ('LM_CB' in model_name or 'Hybrid_LLM' in model_name):
                    bucket_metrics.at[idx, 'model_name'] = f"{llm_model_name} ({model_name})"
            
            # Add bucket info
            bucket_metrics['cold_start_bucket'] = bucket_name
            bucket_metrics['num_users_sampled'] = n_users
            bucket_metrics['num_users_evaluated'] = len(users_with_test)
            bucket_metrics['min_interactions'] = min_interactions
            bucket_metrics['max_interactions'] = max_interactions
            
            all_bucket_results.append(bucket_metrics)
        
        if not all_bucket_results:
            return pd.DataFrame()
        
        results_df = pd.concat(all_bucket_results, ignore_index=True)
        
        # Log summary
        logger.info("\nCold-Start Performance Summary:")
        for bucket_name in results_df['cold_start_bucket'].unique():
            bucket_data = results_df[results_df['cold_start_bucket'] == bucket_name]
            n_users = bucket_data['num_users_sampled'].iloc[0]
            n_evaluated = bucket_data['num_users_evaluated'].iloc[0]
            logger.info(f"\n  {bucket_name} ({n_evaluated}/{n_users} users with test data):")
            for _, row in bucket_data.iterrows():
                model_name = row.get('model_name', 'Unknown')
                ndcg = row.get('ndcg_at_20_mean', 0.0)
                recall = row.get('recall_at_20_mean', 0.0)
                logger.info(f"    {model_name}: NDCG@20={ndcg:.4f}, Recall@20={recall:.4f}")
        
        return results_df

    def _get_model_metadata(self, model_name: str, llm_model_name: str) -> dict:
        """Get embedding dimensions and max tokens for a model"""
        metadata = {
            'embedding_dimensions': None,
            'max_tokens': None
        }
        
        # For LLM/CB models, get dimensions and max_tokens from the embedding provider
        if 'LM_CB' in model_name or 'Hybrid_LLM' in model_name:
            try:
                from src.news_recommender_core_1_1.embedding_providers import get_embedding_provider
                provider = get_embedding_provider(llm_model_name)
                metadata['embedding_dimensions'] = provider.get_embedding_dimension()
                
                # Try to get max_seq_length from the model
                if hasattr(provider, 'model'):
                    if hasattr(provider.model, 'max_seq_length'):
                        metadata['max_tokens'] = provider.model.max_seq_length
                    elif hasattr(provider.model, 'tokenizer') and hasattr(provider.model.tokenizer, 'model_max_length'):
                        # Some models store it in tokenizer
                        max_len = provider.model.tokenizer.model_max_length
                        # Filter out unreasonably large values (some tokenizers default to 1000000000)
                        if max_len < 100000:
                            metadata['max_tokens'] = max_len
                    elif hasattr(provider.model, '_first_module') and hasattr(provider.model._first_module(), 'max_seq_length'):
                        # SentenceTransformer models store it in the transformer module
                        metadata['max_tokens'] = provider.model._first_module().max_seq_length
            except Exception as e:
                logger.warning(f"Could not get model metadata for {llm_model_name}: {e}")
        
        return metadata
    
    def _aggregate_cv_results(
        self,
        fold_results: list,
        dataset_name: str,
        interactions_df: pd.DataFrame,
        articles_df: pd.DataFrame,
        llm_model_name : str
    ) -> pd.DataFrame:
        """
        Aggregate cross-validation results with mean and std
        
        Args:
            fold_results: List of DataFrames from each fold
            dataset_name: Name of the dataset
            interactions_df: Original interactions data
            articles_df: Original articles data
            
        Returns:
            DataFrame with aggregated metrics (mean ± std)
        """
        import numpy as np
        
        # Combine all fold results
        all_folds = pd.concat(fold_results, ignore_index=True)
        
        # Group by model and calculate mean/std for each metric
        metric_cols = [col for col in all_folds.columns if '@' in col]  # recall@20, precision@20, etc.
        
        aggregated = []
        for model in all_folds['model_name'].unique():
            model_data = all_folds[all_folds['model_name'] == model]
            
            row = {
                'fold': dataset_name,
                'model_name': model,
                'llm_model_relevant_only_for_some_fields': llm_model_name,
                'dataset': dataset_name,
            }
            
            # Calculate mean and std for each metric
            for metric in metric_cols:
                values = model_data[metric].values
                row[metric] = np.mean(values)
                row[f'{metric}_std'] = np.std(values)
            
            aggregated.append(row)
        
        result_df = pd.DataFrame(aggregated)
        
        # Add dataset statistics
        item_col = 'post_id' if 'post_id' in articles_df.columns else 'article_id'
        result_df['num_users'] = interactions_df['user_id'].nunique()
        result_df['num_items'] = articles_df[item_col].nunique()
        result_df['num_interactions'] = len(interactions_df)
        result_df['avg_interactions_per_user'] = len(interactions_df) / interactions_df['user_id'].nunique()
        result_df['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        result_df['n_folds'] = len(fold_results)
        
        # Log aggregated results
        logger.info(f"\n=== Aggregated Results for {dataset_name} (n={len(fold_results)} folds) ===")
        for _, row in result_df.iterrows():
            logger.info(f"\n{row['model_name']}:")
            for metric in ['recall@5', 'recall@10', 'recall@20', 'precision@20', 'ndcg@20']:
                if metric in row and f'{metric}_std' in row:
                    logger.info(f"  {metric}: {row[metric]:.4f} ± {row[f'{metric}_std']:.4f}")
        
        return result_df
    
    def run_comparison(
        self,
        datasets: list,
        output_dir: str = './results',
        enable_per_user_eval: bool = False,
        interaction_coefficients: Tuple[float, float, float] = (2.0, 1.0, -2.0),
        cold_start_simulation: bool = False,
        **eval_kwargs
    ):
        """
        Run evaluation across multiple datasets and compare results
        
        Args:
            datasets: List of dataset configurations, e.g.:
                [
                    {'type': 'custom', 'name': 'Custom DB'},
                    {'type': 'mind', 'name': 'MIND-small', 'size': 'small'}
                ]
            output_dir: Directory to save results
            **eval_kwargs: Additional evaluation parameters
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        all_results = []
        
        for dataset_config in datasets:
            dataset_type = dataset_config['type']
            dataset_name = dataset_config['name']
            
            try:
                # Load dataset
                if dataset_type == 'custom':
                    interactions_df, articles_df = self.load_custom_dataset(
                        min_interactions=dataset_config.get('min_interactions', 5),
                        num_users=dataset_config.get('num_users'),
                        interaction_coefficients=interaction_coefficients
                    )
                elif dataset_type == 'mind':
                    interactions_df, articles_df = self.load_mind_dataset(
                        dataset_size=dataset_config.get('size', 'small'),
                        split=dataset_config.get('split', 'train'),
                        include_impressions=dataset_config.get('include_impressions', False),
                        min_interactions=dataset_config.get('min_interactions', 5),
                        interaction_coefficients=interaction_coefficients
                    )
                elif dataset_type == 'movielens':
                    interactions_df, articles_df = self.load_movielens_dataset(
                        dataset_size=dataset_config.get('size', '100k'),
                        rating_threshold=dataset_config.get('rating_threshold', 3.5),
                        min_interactions=dataset_config.get('min_interactions', 5)
                    )
                else:
                    logger.warning(f"Unknown dataset type: {dataset_type}")
                    continue
                
                # Evaluate
                logger.info(f"Dataset loaded: {interactions_df.shape[0]} interactions, {articles_df.shape[0]} articles")
                metrics_df = self.evaluate_on_dataset(
                    interactions_df=interactions_df,
                    articles_df=articles_df,
                    dataset_name=dataset_name,
                    enable_per_user_eval=enable_per_user_eval,
                    interaction_coefficients=interaction_coefficients,
                    cold_start_simulation=cold_start_simulation,
                    **eval_kwargs
                )
                
                if not metrics_df.empty:
                    all_results.append(metrics_df)
                
                # Clean up memory
                del interactions_df, articles_df
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                logger.error(f"Failed to process {dataset_name}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                continue
        
        # Combine and save results
        if all_results:
            combined_results = pd.concat(all_results, ignore_index=True)
            
            # Create timestamped output directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_dir = output_dir / f'run_{timestamp}'
            run_dir.mkdir(parents=True, exist_ok=True)
            
            # 1. Save main results CSV
            results_csv = run_dir / 'metrics.csv'
            combined_results.to_csv(results_csv, index=False)
            logger.info(f"✓ Saved metrics to: {results_csv}")
            
            # 2. Run Wilcoxon signed-rank tests if per-user scores are available
            wilcoxon_results = []
            if hasattr(self, '_per_user_scores') and self._per_user_scores:
                logger.info(f"\n{'='*80}")
                logger.info("RUNNING PAIRWISE WILCOXON SIGNED-RANK TESTS")
                logger.info(f"{'='*80}")
                
                for dataset_name in self._per_user_scores.keys():
                    wilcoxon_df = self.run_pairwise_wilcoxon_tests(
                        self._per_user_scores,
                        dataset_name
                    )
                    if not wilcoxon_df.empty:
                        wilcoxon_results.append(wilcoxon_df)
                
                # Save Wilcoxon test results
                if wilcoxon_results:
                    all_wilcoxon = pd.concat(wilcoxon_results, ignore_index=True)
                    wilcoxon_csv = run_dir / 'wilcoxon_pairwise_tests.csv'
                    all_wilcoxon.to_csv(wilcoxon_csv, index=False)
                    logger.info(f"\n✓ Saved Wilcoxon test results to: {wilcoxon_csv}")
                    
                    # Save significant comparisons only
                    sig_wilcoxon = all_wilcoxon[all_wilcoxon['significant_at_0.05']]
                    if not sig_wilcoxon.empty:
                        sig_csv = run_dir / 'wilcoxon_significant_comparisons.csv'
                        sig_wilcoxon.to_csv(sig_csv, index=False)
                        logger.info(f"✓ Saved significant comparisons to: {sig_csv}")
            
            # 2b. Save cold-start simulation results if available
            if hasattr(self, '_cold_start_results') and self._cold_start_results:
                logger.info(f"\n{'='*80}")
                logger.info("SAVING COLD-START SIMULATION RESULTS")
                logger.info(f"{'='*80}")
                
                all_cold_start = []
                for dataset_name, cold_start_df in self._cold_start_results.items():
                    if not cold_start_df.empty:
                        all_cold_start.append(cold_start_df)
                
                if all_cold_start:
                    combined_cold_start = pd.concat(all_cold_start, ignore_index=True)
                    cold_start_csv = run_dir / 'cold_start_simulation.csv'
                    combined_cold_start.to_csv(cold_start_csv, index=False)
                    logger.info(f"✓ Saved cold-start simulation results to: {cold_start_csv}")
            
            # 3. Save detailed metadata JSON
            metadata = self._create_run_metadata(combined_results, datasets, eval_kwargs)
            metadata_json = run_dir / 'metadata.json'
            with open(metadata_json, 'w') as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"✓ Saved metadata to: {metadata_json}")
            
            # 4. Save summary report (markdown)
            summary_md = run_dir / 'summary.md'
            self._save_summary_report(combined_results, datasets, summary_md, wilcoxon_results if wilcoxon_results else None)
            logger.info(f"✓ Saved summary to: {summary_md}")
            
            # 5. Save per-dataset CSVs
            for dataset in combined_results['dataset'].unique():
                dataset_df = combined_results[combined_results['dataset'] == dataset]
                dataset_file = run_dir / f'{dataset.replace(" ", "_").replace("-", "_").lower()}_metrics.csv'
                dataset_df.to_csv(dataset_file, index=False)
            logger.info(f"✓ Saved per-dataset CSVs")
            
            # 6. Copy log file to results directory
            import shutil
            if LOG_FILE and LOG_FILE.exists():
                log_copy = run_dir / 'run.log'
                shutil.copy(LOG_FILE, log_copy)
                logger.info(f"✓ Saved log file to: {log_copy}")
            
            logger.info(f"\n{'='*60}")
            logger.info(f"All results saved to: {run_dir}")
            logger.info(f"Log file: {LOG_FILE}")
            logger.info(f"{'='*60}\n")
            
            # Print summary comparison
            self._print_comparison_summary(combined_results)
            
            return combined_results
        else:
            logger.warning("No results collected!")
            logging.debug("all_results:")
            logging.debug(all_results)
            raise ValueError("No results collected!")

    def _create_run_metadata(self, results_df: pd.DataFrame, datasets: list, eval_kwargs: dict) -> Dict[str, Any]:
        """Create metadata dictionary for the evaluation run"""
        metadata = {
            'run_info': {
                'timestamp': datetime.now().isoformat(),
                'total_datasets': len(results_df['dataset'].unique()),
                'total_models': len(results_df['model_name'].unique()),
                'evaluation_config': eval_kwargs
            },
            'datasets': {},
            'best_models': {}
        }
        
        # Per-dataset statistics
        for dataset in results_df['dataset'].unique():
            dataset_df = results_df[results_df['dataset'] == dataset]
            if not dataset_df.empty:
                row = dataset_df.iloc[0]
                metadata['datasets'][dataset] = {
                    'num_users': int(row.get('num_users', 0)),
                    'num_items': int(row.get('num_items', 0)),
                    'num_interactions': int(row.get('num_interactions', 0)),
                    'avg_interactions_per_user': float(row.get('avg_interactions_per_user', 0)),
                    'models_evaluated': dataset_df['model_name'].tolist()
                }

                # Find best model for this dataset
                best_idx = dataset_df['recall_at_20_mean'].idxmax()
                if pd.notna(best_idx):
                    best_model = dataset_df.loc[best_idx]
                    metadata['best_models'][dataset] = {
                        'model_name': best_model['model_name'],
                        'recall@20': float(best_model.get('recall_at_20_mean', 0)),
                        'precision@20': float(best_model.get('precision_at_20_mean', 0)),
                        'ndcg@20': float(best_model.get('ndcg_at_20_mean', 0))
                    }
        
        return metadata
    
    def _save_summary_report(self, results_df: pd.DataFrame, datasets: list, output_file: Path, wilcoxon_results: list = None):
        """Save a markdown summary report"""
        with open(output_file, 'w') as f:
            f.write("# Unified Evaluation Summary\n\n")
            f.write(f"**Run Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Datasets Evaluated:** {len(results_df['dataset'].unique())}\n\n")
            f.write(f"**Models Tested:** {', '.join(results_df['model_name'].unique())}\n\n")
            
            f.write("## Dataset Statistics\n\n")
            f.write("| Dataset | Users | Items | Interactions | Avg/User |\n")
            f.write("|---------|-------|-------|--------------|----------|\n")
            
            for dataset in results_df['dataset'].unique():
                dataset_df = results_df[results_df['dataset'] == dataset]
                if not dataset_df.empty:
                    row = dataset_df.iloc[0]
                    f.write(f"| {dataset} | {row.get('num_users', 0):.0f} | "
                           f"{row.get('num_items', 0):.0f} | "
                           f"{row.get('num_interactions', 0):.0f} | "
                           f"{row.get('avg_interactions_per_user', 0):.1f} |\n")
            
            f.write("\n## Performance Results\n\n")
            
            for dataset in results_df['dataset'].unique():
                f.write(f"\n### {dataset}\n\n")
                f.write("| Model | Recall@20 | Precision@20 | NDCG@20 |\n")
                f.write("|-------|-----------|--------------|---------|\n")
                
                dataset_df = results_df[results_df['dataset'] == dataset]
                for _, row in dataset_df.iterrows():
                    f.write(f"| {row['model_name']} | "
                           f"{row.get('recall_at_20_mean', 0):.4f} | "
                           f"{row.get('precision_at_20_mean', 0):.4f} | "
                           f"{row.get('ndcg_at_20_mean', 0):.4f} |\n")
            
            f.write("\n## Best Models\n\n")
            f.write("| Dataset | Best Model | Recall@20 | Precision@20 | NDCG@20 |\n")
            f.write("|---------|------------|-----------|--------------|---------|\n")
            
            for dataset in results_df['dataset'].unique():
                dataset_df = results_df[results_df['dataset'] == dataset]
                if not dataset_df.empty:
                    best_idx = dataset_df['recall_at_20_mean'].idxmax()
                    if pd.notna(best_idx):
                        best = dataset_df.loc[best_idx]
                        f.write(f"| {dataset} | {best['model_name']} | "
                                f"{best.get('recall_at_20_mean', 0):.4f} | "
                                f"{best.get('precision_at_20_mean', 0):.4f} | "
                                f"{best.get('ndcg_at_20_mean', 0):.4f} |\n")
            
            # Add Wilcoxon test results if available
            if wilcoxon_results:
                f.write("\n## Statistical Significance Tests (Wilcoxon Signed-Rank)\n\n")
                f.write("Pairwise comparisons of per-user NDCG@20 scores:\n\n")
                
                for wilcoxon_df in wilcoxon_results:
                    if not wilcoxon_df.empty:
                        dataset = wilcoxon_df.iloc[0]['dataset']
                        f.write(f"\n### {dataset}\n\n")
                        f.write("| Model A | Model B | Mean Diff | p-value | Effect Size (r) | Significant |\n")
                        f.write("|---------|---------|-----------|---------|-----------------|-------------|\n")
                        
                        # Show top 10 most significant comparisons
                        for _, row in wilcoxon_df.head(10).iterrows():
                            sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else 'ns'
                            f.write(f"| {row['model_a']} | {row['model_b']} | "
                                   f"{row['mean_diff']:+.4f} | {row['p_value']:.4f} | "
                                   f"{row['effect_size_r']:.3f} | {sig} |\n")
                
                f.write("\n**Significance levels:** *** p<0.001, ** p<0.01, * p<0.05, ns = not significant\n")
    
    def run_pairwise_wilcoxon_tests(
        self,
        per_user_scores: Dict[str, Dict[str, np.ndarray]],
        dataset_name: str
    ) -> pd.DataFrame:
        """
        Run Wilcoxon signed-rank tests comparing per-user NDCG@20 scores between models.
        
        Args:
            per_user_scores: Dict[dataset][model_name] -> array of per-user NDCG@20 scores
            dataset_name: Name of the dataset
            
        Returns:
            DataFrame with pairwise comparison results
        """
        if dataset_name not in per_user_scores or len(per_user_scores[dataset_name]) < 2:
            logger.warning(f"Not enough models for pairwise testing on {dataset_name}")
            return pd.DataFrame()
        
        models = list(per_user_scores[dataset_name].keys())
        results = []
        
        # Find TF-IDF model for baseline comparisons
        tfidf_model = None
        for model in models:
            if 'TfIdf' in model or 'tfidf' in model.lower():
                tfidf_model = model
                break
        
        # Run all pairwise comparisons
        for i, model_a in enumerate(models):
            for model_b in models[i+1:]:
                scores_a = per_user_scores[dataset_name][model_a]
                scores_b = per_user_scores[dataset_name][model_b]
                
                # Ensure same users (intersection)
                min_len = min(len(scores_a), len(scores_b))
                scores_a = scores_a[:min_len]
                scores_b = scores_b[:min_len]
                
                if len(scores_a) < 3:
                    logger.warning(f"Not enough paired samples for {model_a} vs {model_b}")
                    continue
                
                # Wilcoxon signed-rank test
                try:
                    statistic, p_value = stats.wilcoxon(scores_a, scores_b, alternative='two-sided')
                    
                    # Effect size: rank-biserial correlation
                    n = len(scores_a)
                    r = 1 - (2 * statistic) / (n * (n + 1))
                    
                    # Mean difference
                    mean_diff = np.mean(scores_a) - np.mean(scores_b)
                    
                    results.append({
                        'dataset': dataset_name,
                        'model_a': model_a,
                        'model_b': model_b,
                        'mean_a': np.mean(scores_a),
                        'mean_b': np.mean(scores_b),
                        'mean_diff': mean_diff,
                        'wilcoxon_statistic': statistic,
                        'p_value': p_value,
                        'effect_size_r': r,
                        'n_users': n,
                        'significant_at_0.05': p_value < 0.05,
                        'significant_at_0.01': p_value < 0.01
                    })
                except Exception as e:
                    logger.warning(f"Wilcoxon test failed for {model_a} vs {model_b}: {e}")
        
        if not results:
            return pd.DataFrame()
        
        results_df = pd.DataFrame(results)
        
        # Sort by p-value
        results_df = results_df.sort_values('p_value')
        
        # Log key comparisons
        logger.info(f"\n{'='*80}")
        logger.info(f"PAIRWISE WILCOXON SIGNED-RANK TESTS - {dataset_name}")
        logger.info(f"{'='*80}")
        
        if tfidf_model:
            logger.info(f"\n--- Comparisons vs TF-IDF Baseline ---")
            tfidf_comparisons = results_df[
                (results_df['model_a'] == tfidf_model) | (results_df['model_b'] == tfidf_model)
            ]
            for _, row in tfidf_comparisons.iterrows():
                other_model = row['model_b'] if row['model_a'] == tfidf_model else row['model_a']
                diff = row['mean_diff'] if row['model_a'] == tfidf_model else -row['mean_diff']
                sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else 'ns'
                logger.info(f"  {other_model} vs TF-IDF:")
                logger.info(f"    Mean NDCG@20 diff: {diff:+.4f} (p={row['p_value']:.4f} {sig}, r={row['effect_size_r']:.3f}, n={row['n_users']})")
        
        logger.info(f"\n--- Top 5 Most Significant Differences ---")
        for idx, row in results_df.head(5).iterrows():
            sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else 'ns'
            logger.info(f"  {row['model_a']} vs {row['model_b']}:")
            logger.info(f"    Mean diff: {row['mean_diff']:+.4f} (p={row['p_value']:.4f} {sig}, r={row['effect_size_r']:.3f})")
        
        return results_df
    
    def _print_comparison_summary(self, results_df: pd.DataFrame):
        """Print a comparison summary across datasets"""
        logger.info("\n" + "="*80)
        logger.info("CROSS-DATASET COMPARISON SUMMARY")
        logger.info("="*80)
        
        # Group by dataset and model
        for dataset in results_df['dataset'].unique():
            logger.info(f"\n--- {dataset} ---")
            dataset_results = results_df[results_df['dataset'] == dataset]
            
            for model in dataset_results['model_name'].unique():
                model_results = dataset_results[dataset_results['model_name'] == model]
                if not model_results.empty:
                    row = model_results.iloc[0]
                    logger.info(f"  {model}:")
                    logger.info(f"    Recall@20: {row.get('recall_at_20_mean', 0):.4f}")
                    logger.info(f"    Precision@20: {row.get('precision_at_20_mean', 0):.4f}")
                    logger.info(f"    NDCG@20: {row.get('ndcg_at_20_mean', 0):.4f}")


def main():
    """Main entry point with CLI arguments"""
    parser = argparse.ArgumentParser(
        description='Unified evaluation for recommender systems across multiple datasets'
    )
    
    parser.add_argument(
        '--datasets',
        nargs='+',
        choices=['custom', 'mind-small', 'mind-large', 'movielens-100k', 'movielens-1m', 'movielens-25m'],
        default=['custom', 'mind-small', 'movielens-100k'],
        help='Datasets to evaluate on'
    )
    
    parser.add_argument(
        '--llm-model',
        type=str,
        default='all-MiniLM-L6-v2',
        help='LLM model for embeddings'
    )
    
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=['random', 'tfidf', 'bm25', 'llm', 'neural_cf', 'popularity', 'cf_svd', 'cf_simple_mf',
                 'hybrid_llm', 'hybrid_tfidf'],
        default=DEFAULT_METHODS,
        help='Methods to evaluate (default: random tfidf llm)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./results',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--mind-impressions',
        action='store_true',
        help='Include MIND impressions as VIEW interactions'
    )
    
    parser.add_argument(
        '--n-folds',
        type=int,
        default=1,
        help='Number of cross-validation folds (default: 1 = single split). Set to 5+ for statistical confidence.'
    )
    
    parser.add_argument(
        '--count-views-as-positive',
        action='store_true',
        default=False,
        help='Count VIEW interactions as positive signals (in addition to LIKE). Default: only LIKE counts as positive.'
    )
    
    parser.add_argument(
        '--per-user-eval',
        action='store_true',
        default=False,
        help='Enable per-user NDCG@20 score collection for Wilcoxon signed-rank tests. Requires exactly 2 methods.'
    )
    parser.add_argument(
        '--interaction-coeff-grid',
        nargs=3,
        type=float,
        metavar=('LIKE_BASE', 'VIEW_BASE', 'DISLIKE_BASE'),
        help='Enable a 5-point grid sweep around the provided coefficients (custom dataset only).'
    )
    
    parser.add_argument(
        '--cold-start-simulation',
        action='store_true',
        default=False,
        help='Run cold-start simulation: evaluate performance across user interaction count buckets (1-2, 3-5, 6-10, 11-20, 21+) to measure degradation.'
    )
    
    args = parser.parse_args()
    logger.info(f"Starting evaluation with args: {args}")
    
    # Validate per-user-eval requirements
    if args.per_user_eval:
        if len(args.methods) != 2:
            logger.error(f"ERROR: --per-user-eval requires exactly 2 methods, but {len(args.methods)} were specified: {args.methods}")
            logger.error("Example: --methods tfidf llm --per-user-eval")
            sys.exit(1)
        if args.n_folds > 1:
            logger.error("ERROR: --per-user-eval is only supported with single-split evaluation (n_folds=1)")
            logger.error("Remove --n-folds or set it to 1")
            sys.exit(1)
        logger.info(f"✓ Per-user evaluation enabled for pairwise comparison: {args.methods[0]} vs {args.methods[1]}")
    
    # Build dataset configurations
    dataset_configs = []
    
    if 'custom' in args.datasets:
        dataset_configs.append({
            'type': 'custom',
            'name': 'Custom-DB',
            'min_interactions': 5,
        })
    
    if 'mind-small' in args.datasets:
        dataset_configs.append({
            'type': 'mind',
            'name': 'MIND-small',
            'size': 'small',
            'split': 'train',
            'include_impressions': args.mind_impressions,
            'min_interactions': 5,
        })
    
    if 'mind-large' in args.datasets:
        dataset_configs.append({
            'type': 'mind',
            'name': 'MIND-large',
            'size': 'large',
            'split': 'train',
            'include_impressions': args.mind_impressions,
            'min_interactions': 5
        })
    
    if 'movielens-100k' in args.datasets:
        dataset_configs.append({
            'type': 'movielens',
            'name': 'MovieLens-100K',
            'size': '100k',
            'rating_threshold': 3.5,
            'min_interactions': 5
        })
    
    if 'movielens-1m' in args.datasets:
        dataset_configs.append({
            'type': 'movielens',
            'name': 'MovieLens-1M',
            'size': '1m',
            'rating_threshold': 3.5,
            'min_interactions': 5
        })
    
    if 'movielens-25m' in args.datasets:
        dataset_configs.append({
            'type': 'movielens',
            'name': 'MovieLens-25M',
            'size': '25m',
            'rating_threshold': 3.5,
            'min_interactions': 5
        })
    
    # Run evaluation
    evaluator = UnifiedDatasetEvaluator()
    results = None

    if args.interaction_coeff_grid:
        # Ensure every dataset in the run knows how to apply coefficient weights
        unsupported = [ds for ds in args.datasets if ds not in {'custom', 'mind-small', 'mind-large'}]
        if unsupported:
            logger.error('--interaction-coeff-grid is only supported for custom and MIND datasets. Unsupported selections: %s', unsupported)
            sys.exit(1)

        base_like, base_view, base_dislike = args.interaction_coeff_grid
        deltas = (-1.0, -0.5, 0.0, 0.5, 1.0)
        sweep_values = [
            (round(base_like + dl, 3), round(base_view + dv, 3), round(base_dislike + dd, 3))
            for dv in deltas for dd in deltas for dl in deltas
        ]
        logger.info(f"Running interaction coefficient grid sweep with {len(sweep_values)} combinations...")

        for coeffs in sweep_values:
            like_c, view_c, dislike_c = coeffs
            logger.info(f"\n=== Interaction coefficients: LIKE={like_c}, VIEW={view_c}, DISLIKE={dislike_c} ===")
            coeff_output_dir = os.path.join(
                args.output_dir,
                f"coeff_like{like_c:+.2f}_view{view_c:+.2f}_dislike{dislike_c:+.2f}"
            )
            results = evaluator.run_comparison(
                datasets=dataset_configs,
                output_dir=coeff_output_dir,
                methods=args.methods,
                llm_model_name=args.llm_model,
                n_splits=args.n_folds,  # Pass through cross-validation parameter
                count_views_as_positive=args.count_views_as_positive,
                enable_per_user_eval=args.per_user_eval,
                interaction_coefficients=coeffs,
                cold_start_simulation=args.cold_start_simulation
            )
    else:
        results = evaluator.run_comparison(
            datasets=dataset_configs,
            output_dir=args.output_dir,
            methods=args.methods,
            llm_model_name=args.llm_model,
            n_splits=args.n_folds,  # Pass through cross-validation parameter
            count_views_as_positive=args.count_views_as_positive,
            enable_per_user_eval=args.per_user_eval,
            cold_start_simulation=args.cold_start_simulation
        )
    
    logger.info("\nEvaluation complete!")
    logger.info(results)


if __name__ == '__main__':
    main()
