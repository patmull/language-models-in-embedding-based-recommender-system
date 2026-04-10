"""
MIND Dataset Loader for News Recommender Evaluation

This module provides functionality to download, parse, and transform the Microsoft News Dataset (MIND)
into the format expected by the existing evaluation pipeline.

MIND Dataset: https://msnews.github.io/
Paper: "MIND: A Large-scale Dataset for News Recommendation" (ACL 2020)

Dataset Structure:
- behaviors.tsv: User impression logs (user_id, time, history, impressions)
- news.tsv: News article metadata (news_id, category, subcategory, title, abstract, url, entities)

Our Transform:
- behaviors → interactions_df (user_id, article_id, interaction_type, timestamp, recommendation_strength)
- news → articles_df (article_id, title, full_text, category, published_at)
"""

import os
import zipfile
import logging
from pathlib import Path
from typing import Tuple, Optional, Dict, List
from datetime import datetime

import pandas as pd
import requests
from tqdm import tqdm

try:
    from datasets import load_dataset
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False
    logging.warning("HuggingFace datasets not available. Install with: pip install datasets")

logger = logging.getLogger(__name__)


class MINDDatasetLoader:
    """
    Loader for Microsoft News Dataset (MIND)
    
    Transforms MIND data format into the format expected by the evaluation pipeline:
    - interactions_df: user-article interactions with implicit feedback
    - articles_df: news articles with metadata
    """
    
    # Alternative download URLs (Microsoft's blob storage changed access policies)
    # Now using multiple fallback options
    MIND_URLS_ALTERNATIVE = {
        'small_train': 'https://recodatasets.z20.web.core.windows.net/newsrec/MINDsmall_train.zip',
        'small_dev': 'https://recodatasets.z20.web.core.windows.net/newsrec/MINDsmall_dev.zip',
        'large_train': 'https://recodatasets.z20.web.core.windows.net/newsrec/MINDlarge_train.zip',
        'large_dev': 'https://recodatasets.z20.web.core.windows.net/newsrec/MINDlarge_dev.zip',
    }
    
    # HuggingFace dataset ID (multiple options to try)
    HF_DATASET_NAMES = [
        "microsoft/MIND",  # Official if available
        "mind",            # Short form
        "recohut/mind"     # Community maintained
    ]
    
    def __init__(self, data_dir: str = './data/mind'):
        """
        Initialize MIND dataset loader
        
        Args:
            data_dir: Directory to store downloaded MIND data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def download_dataset(self, dataset_size: str = 'small', split: str = 'train', use_huggingface: bool = True) -> Path:
        """
        Download MIND dataset if not already present
        
        Args:
            dataset_size: 'small' or 'large'
            split: 'train' or 'dev'
            use_huggingface: Try HuggingFace datasets first (recommended)
            
        Returns:
            Path to extracted dataset directory
        """
        key = f'{dataset_size}_{split}'
        extract_dir = self.data_dir / f'MIND{dataset_size}_{split}'
        
        # Check if already extracted
        if extract_dir.exists() and (extract_dir / 'behaviors.tsv').exists():
            logger.info(f"Dataset already exists at {extract_dir}")
            return extract_dir
        
        # Try HuggingFace datasets first
        if use_huggingface and HF_DATASETS_AVAILABLE:
            try:
                logger.info("Attempting to load from HuggingFace datasets...")
                return self._download_from_huggingface(dataset_size, split, extract_dir)
            except Exception as e:
                logger.warning(f"HuggingFace download failed: {e}. Trying direct download...")
        
        # Fallback to direct download
        if key not in self.MIND_URLS_ALTERNATIVE:
            raise ValueError(f"Invalid dataset configuration. Must be one of: {list(self.MIND_URLS_ALTERNATIVE.keys())}")
        
        url = self.MIND_URLS_ALTERNATIVE[key]
        zip_path = self.data_dir / f'MIND{dataset_size}_{split}.zip'
        
        # Download if needed
        if not zip_path.exists():
            logger.info(f"Downloading MIND dataset from {url}")
            self._download_file(url, zip_path)
        
        # Extract
        logger.info(f"Extracting to {extract_dir}")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        
        return extract_dir
    
    def _download_from_huggingface(self, dataset_size: str, split: str, extract_dir: Path) -> Path:
        """
        Download MIND dataset from HuggingFace datasets
        
        Args:
            dataset_size: 'small' or 'large'
            split: 'train' or 'dev'
            extract_dir: Directory to save extracted files
            
        Returns:
            Path to extracted dataset directory
        """
        # Map our split names to HuggingFace split names
        hf_split = 'train' if split == 'train' else 'validation'
        hf_config = f'mind_{dataset_size}'
        
        # Try multiple dataset names
        dataset = None
        last_error = None
        
        for dataset_name in self.HF_DATASET_NAMES:
            try:
                logger.info(f"Trying to load {dataset_name}/{hf_config}/{hf_split} from HuggingFace...")
                dataset = load_dataset(dataset_name, hf_config, split=hf_split, trust_remote_code=True)
                logger.info(f"Successfully loaded from {dataset_name}")
                break
            except Exception as e:
                logger.warning(f"Failed to load from {dataset_name}: {e}")
                last_error = e
                continue
        
        if dataset is None:
            raise RuntimeError(f"Could not load MIND dataset from any HuggingFace source. Last error: {last_error}")
        
        # Create extract directory
        extract_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert to TSV format (MIND original format)
        # Extract news and behaviors DataFrames
        behaviors_data = []
        news_data = []
        news_seen = set()
        
        logger.info("Converting HuggingFace dataset to MIND TSV format...")
        
        for idx, example in enumerate(tqdm(dataset, desc="Processing examples")):
            # Process behaviors
            impression_id = example.get('impression_id', f'I{idx}')
            user_id = example.get('user_id', f'U{idx}')
            time = example.get('time', '')
            history = ' '.join(example.get('history', [])) if example.get('history') else ''
            
            # Process impressions
            impressions_list = []
            if 'impressions' in example and example['impressions']:
                for imp in example['impressions']:
                    # Format: news_id-label
                    news_id = imp.get('news_id', '')
                    label = imp.get('label', 0)
                    impressions_list.append(f"{news_id}-{label}")
            
            impressions = ' '.join(impressions_list) if impressions_list else ''
            
            behaviors_data.append([impression_id, user_id, time, history, impressions])
            
            # Collect unique news articles
            if 'candidate_news' in example:
                for news in example['candidate_news']:
                    news_id = news.get('news_id', '')
                    if news_id and news_id not in news_seen:
                        news_seen.add(news_id)
                        news_data.append([
                            news_id,
                            news.get('category', ''),
                            news.get('subcategory', ''),
                            news.get('title', ''),
                            news.get('abstract', ''),
                            news.get('url', ''),
                            '',  # title_entities (not in HF version)
                            ''   # abstract_entities (not in HF version)
                        ])
        
        # Save as TSV files
        behaviors_df = pd.DataFrame(behaviors_data)
        behaviors_path = extract_dir / 'behaviors.tsv'
        behaviors_df.to_csv(behaviors_path, sep='\t', header=False, index=False)
        logger.info(f"Saved behaviors to {behaviors_path}")
        
        news_df = pd.DataFrame(news_data)
        news_path = extract_dir / 'news.tsv'
        news_df.to_csv(news_path, sep='\t', header=False, index=False)
        logger.info(f"Saved news to {news_path}")
        
        return extract_dir
    
    def _download_file(self, url: str, output_path: Path):
        """Download file with progress bar"""
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        
        with open(output_path, 'wb') as f, tqdm(
            total=total_size,
            unit='B',
            unit_scale=True,
            desc=output_path.name
        ) as pbar:
            for chunk in response.iter_content(block_size):
                f.write(chunk)
                pbar.update(len(chunk))
    
    def load_news(self, dataset_dir: Path) -> pd.DataFrame:
        """
        Load and parse news.tsv file
        
        Format: [News ID] [Category] [SubCategory] [Title] [Abstract] [URL] [Title Entities] [Abstract Entities]
        
        Returns:
            DataFrame with news metadata
        """
        news_path = dataset_dir / 'news.tsv'
        
        logger.info(f"Loading news from {news_path}")
        
        # Column names based on MIND documentation
        columns = ['news_id', 'category', 'subcategory', 'title', 'abstract', 
                   'url', 'title_entities', 'abstract_entities']
        
        df = pd.read_csv(
            news_path,
            sep='\t',
            header=None,
            names=columns,
            quoting=3,  # QUOTE_NONE - don't interpret quotes
            encoding='utf-8'
        )
        
        logger.info(f"Loaded {len(df)} news articles")
        return df
    
    def load_behaviors(self, dataset_dir: Path) -> pd.DataFrame:
        """
        Load and parse behaviors.tsv file
        
        Format: [Impression ID] [User ID] [Time] [History] [Impressions]
        - History: Space-separated list of clicked news IDs
        - Impressions: Space-separated list of news_id-label pairs (label: 0=not clicked, 1=clicked)
        
        Returns:
            DataFrame with user behaviors
        """
        behaviors_path = dataset_dir / 'behaviors.tsv'
        
        logger.info(f"Loading behaviors from {behaviors_path}")
        
        columns = ['impression_id', 'user_id', 'time', 'history', 'impressions']
        
        df = pd.read_csv(
            behaviors_path,
            sep='\t',
            header=None,
            names=columns,
            encoding='utf-8'
        )
        
        logger.info(f"Loaded {len(df)} behavior records")
        return df
    
    def transform_to_interactions(
        self,
        behaviors_df: pd.DataFrame,
        include_impressions: bool = True,
        min_user_interactions: int = 5,
        interaction_coefficients: Tuple[float, float, float] = (2.0, 1.0, -2.0),
        apply_weights: bool = True
    ) -> pd.DataFrame:
        """
        Transform MIND behaviors into interactions_df format
        
        Args:
            behaviors_df: DataFrame from load_behaviors()
            include_impressions: If True, include non-clicked impressions as negative feedback
            min_user_interactions: Minimum interactions per user to keep
            
        Returns:
            DataFrame with columns: [user_id, article_id, interaction_type, timestamp, recommendation_strength]
        """
        import gc
        
        logger.info("Transforming behaviors to interactions (ultra memory-efficient mode)...")

        like_coeff, view_coeff, dislike_coeff = interaction_coefficients
        weight_map = {
            'LIKE': like_coeff,
            'VIEW': view_coeff,
            'DISLIKE': dislike_coeff
        }
        
        # CRITICAL: Limit dataset size to prevent OOM
        MAX_BEHAVIORS = 10000  # Process max 10k behaviors (conservative to prevent OOM)
        if len(behaviors_df) > MAX_BEHAVIORS:
            logger.warning(f"MEMORY LIMIT: Sampling {MAX_BEHAVIORS} behaviors from {len(behaviors_df)} to prevent OOM")
            behaviors_df = behaviors_df.sample(n=MAX_BEHAVIORS, random_state=42).reset_index(drop=True)
        
        # Process in ultra-small batches and build incrementally
        all_interactions = []
        batch_size = 500  # Process only 500 rows at a time
        num_batches = (len(behaviors_df) + batch_size - 1) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(behaviors_df))
            
            batch_interactions = []
            
            # Process mini-batch
            for idx in range(start_idx, end_idx):
                row = behaviors_df.iloc[idx]
                user_id = row['user_id']
                timestamp = pd.to_datetime(row['time'])
                
                # Process history
                if pd.notna(row['history']) and row['history']:
                    for article_id in row['history'].split():
                        interaction = {
                            'user_id': user_id,
                            'article_id': article_id,
                            'interaction_type': 'LIKE',
                            'timestamp': timestamp
                        }
                        if apply_weights:
                            interaction['recommendation_strength'] = weight_map['LIKE']
                        batch_interactions.append(interaction)
                
                # Process impressions (clicked always; non-clicked optionally as VIEW)
                if pd.notna(row['impressions']) and row['impressions']:
                    for item in row['impressions'].split():
                        try:
                            article_id, label = item.rsplit('-', 1)
                        except ValueError:
                            continue

                        if label == '1':
                            interaction_type = 'LIKE'
                            strength = weight_map['LIKE']
                        elif include_impressions:
                            interaction_type = 'VIEW'
                            strength = weight_map['VIEW']
                        else:
                            continue

                        interaction = {
                            'user_id': user_id,
                            'article_id': article_id,
                            'interaction_type': interaction_type,
                            'timestamp': timestamp
                        }
                        if apply_weights:
                            interaction['recommendation_strength'] = strength
                        batch_interactions.append(interaction)
            
            # Add to main list and free batch memory
            all_interactions.extend(batch_interactions)
            del batch_interactions
            gc.collect()
            
            if (batch_idx + 1) % 20 == 0:
                logger.info(f"Processed {batch_idx + 1}/{num_batches} batches ({len(all_interactions)} interactions)...")
        
        # Create final DataFrame
        interactions_df = pd.DataFrame(all_interactions)
        del all_interactions
        gc.collect()
        
        logger.info(f"Created {len(interactions_df)} interactions from behaviors")
        
        # Filter users with minimum interactions
        user_counts = interactions_df['user_id'].value_counts()
        valid_users = user_counts[user_counts >= min_user_interactions].index
        interactions_df = interactions_df[interactions_df['user_id'].isin(valid_users)]
        
        logger.info(f"After filtering: {len(interactions_df)} interactions from {len(valid_users)} users")
        
        return interactions_df
    
    def transform_to_articles(self, news_df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform MIND news into articles_df format
        
        Args:
            news_df: DataFrame from load_news()
            
        Returns:
            DataFrame with columns: [article_id, title, full_text, category, published_at]
        """
        # Combine title and abstract for full_text
        news_df['full_text'] = (
            news_df['title'].fillna('') + ' ' + news_df['category'] + ' ' + news_df['subcategory'] + ' ' + news_df['abstract'].fillna('')
        ).str.strip()
        
        # Create articles_df in expected format
        articles_df = pd.DataFrame({
            'article_id': news_df['news_id'],
            'title': news_df['title'].fillna(''),
            'full_text': news_df['full_text'],
            'category': news_df['category'].fillna('Unknown'),
            'subcategory': news_df['subcategory'].fillna(''),
            'url': news_df['url'].fillna(''),
            'published_at': pd.NaT  # MIND doesn't include publish dates
        })
        
        logger.info(f"Transformed {len(articles_df)} articles")
        
        return articles_df
    
    def load_and_transform(
        self,
        dataset_size: str = 'small',
        split: str = 'train',
        include_impressions: bool = False,
        min_user_interactions: int = 5,
        interaction_coefficients: Tuple[float, float, float] = (2.0, 1.0, -2.0),
        apply_weights: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Complete pipeline: download, load, and transform MIND dataset
        
        Args:
            dataset_size: 'small' or 'large'
            split: 'train' or 'dev'
            include_impressions: Include non-clicked impressions as VIEW interactions
            min_user_interactions: Minimum interactions per user
            
        Returns:
            Tuple of (interactions_df, articles_df) ready for evaluation pipeline
        """
        # Download and extract
        dataset_dir = self.download_dataset(dataset_size, split)
        
        # Load raw data
        news_df = self.load_news(dataset_dir)
        behaviors_df = self.load_behaviors(dataset_dir)
        
        # Transform to pipeline format
        interactions_df = self.transform_to_interactions(
            behaviors_df,
            include_impressions=include_impressions,
            min_user_interactions=min_user_interactions,
            interaction_coefficients=interaction_coefficients,
            apply_weights=apply_weights
        )
        
        # Filter news_df BEFORE transformation to reduce memory usage
        article_ids_in_interactions = set(interactions_df['article_id'].unique())
        news_df = news_df[news_df['news_id'].isin(article_ids_in_interactions)]
        logger.info(f"Filtered to {len(news_df)} articles that have interactions (memory optimization)")
        
        articles_df = self.transform_to_articles(news_df)
        
        logger.info(f"\n=== MIND Dataset Summary ===")
        logger.info(f"Total articles: {len(articles_df)}")
        logger.info(f"Total users: {interactions_df['user_id'].nunique()}")
        logger.info(f"Total interactions: {len(interactions_df)}")
        logger.info(f"Interaction types: {interactions_df['interaction_type'].value_counts().to_dict()}")
        logger.info(f"Avg interactions per user: {len(interactions_df) / interactions_df['user_id'].nunique():.2f}")
        
        return interactions_df, articles_df


def test_mind_loader():
    """Test function to verify MIND dataset loading"""
    logger.setLevel(logging.INFO)
    logging.basicConfig(level=logging.INFO)
    
    # Initialize loader
    loader = MINDDatasetLoader(data_dir='./data/mind')
    
    # Load MIND-small dataset (faster for testing)
    interactions_df, articles_df = loader.load_and_transform(
        dataset_size='small',
        split='train',
        include_impressions=False,  # Start with clicks only
        min_user_interactions=5
    )
    
    # Display sample data
    print("\n=== Sample Interactions ===")
    print(interactions_df.head(10))
    print(f"\nInteractions shape: {interactions_df.shape}")
    print(f"Columns: {interactions_df.columns.tolist()}")
    
    print("\n=== Sample Articles ===")
    print(articles_df.head(10))
    print(f"\nArticles shape: {articles_df.shape}")
    print(f"Columns: {articles_df.columns.tolist()}")
    
    # Check data quality
    print("\n=== Data Quality Checks ===")
    print(f"Missing values in interactions: {interactions_df.isnull().sum().sum()}")
    print(f"Missing values in articles: {articles_df.isnull().sum().sum()}")
    print(f"Users with >20 interactions: {(interactions_df['user_id'].value_counts() > 20).sum()}")
    
    return interactions_df, articles_df


if __name__ == '__main__':
    # Run test when script is executed directly
    test_mind_loader()
