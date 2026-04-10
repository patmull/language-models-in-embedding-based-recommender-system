"""
MovieLens Dataset Loader for Recommender Evaluation

This module provides functionality to download, parse, and transform the MovieLens dataset
into the format expected by the existing evaluation pipeline.

MovieLens Dataset: https://grouplens.org/datasets/movielens/
Paper: "The MovieLens Datasets: History and Context" (2015)

Dataset Structure:
- ratings.csv: User-item ratings (userId, movieId, rating, timestamp)
- movies.csv: Movie metadata (movieId, title, genres)

Our Transform:
- ratings → interactions_df (user_id, article_id, interaction_type, timestamp, recommendation_strength)
- movies → articles_df (article_id, title, full_text, category, published_at)
"""

import os
import zipfile
import logging
from pathlib import Path
from typing import Tuple, Optional
from datetime import datetime

import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)


class MovieLensDatasetLoader:
    """
    Loader for MovieLens Dataset
    
    Transforms MovieLens data format into the format expected by the evaluation pipeline:
    - interactions_df: user-item interactions with explicit ratings
    - articles_df: movies with metadata (treated as "articles" for unified evaluation)
    """
    
    # MovieLens dataset URLs
    MOVIELENS_URLS = {
        '100k': 'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
        '1m': 'https://files.grouplens.org/datasets/movielens/ml-1m.zip',
        '10m': 'https://files.grouplens.org/datasets/movielens/ml-10m.zip',
        '25m': 'https://files.grouplens.org/datasets/movielens/ml-25m.zip',
        'latest-small': 'https://files.grouplens.org/datasets/movielens/ml-latest-small.zip',
    }
    
    def __init__(self, data_dir: str = './data/movielens'):
        """
        Initialize MovieLens dataset loader
        
        Args:
            data_dir: Directory to store downloaded MovieLens data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def download_dataset(self, dataset_size: str = '100k') -> Path:
        """
        Download MovieLens dataset if not already present
        
        Args:
            dataset_size: '100k', '1m', '10m', '25m', or 'latest-small'
            
        Returns:
            Path to extracted dataset directory
        """
        if dataset_size not in self.MOVIELENS_URLS:
            raise ValueError(f"Invalid dataset size. Must be one of: {list(self.MOVIELENS_URLS.keys())}")
        
        url = self.MOVIELENS_URLS[dataset_size]
        zip_filename = f'ml-{dataset_size}.zip'
        zip_path = self.data_dir / zip_filename
        
        # Determine extract directory name
        if dataset_size == 'latest-small':
            extract_dir = self.data_dir / 'ml-latest-small'
        else:
            extract_dir = self.data_dir / f'ml-{dataset_size}'
        
        # Check if already extracted
        if extract_dir.exists() and self._verify_dataset_files(extract_dir, dataset_size):
            logger.info(f"Dataset already exists at {extract_dir}")
            return extract_dir
        
        # Download if needed
        if not zip_path.exists():
            logger.info(f"Downloading MovieLens-{dataset_size} from {url}")
            self._download_file(url, zip_path)
        
        # Extract
        logger.info(f"Extracting to {extract_dir.parent}")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir.parent)
        
        return extract_dir
    
    def _verify_dataset_files(self, dataset_dir: Path, dataset_size: str) -> bool:
        """Verify that required dataset files exist"""
        if dataset_size == '100k':
            # MovieLens 100K uses different file structure
            return (dataset_dir / 'u.data').exists() and (dataset_dir / 'u.item').exists()
        else:
            # Modern MovieLens format
            return (dataset_dir / 'ratings.csv').exists() and (dataset_dir / 'movies.csv').exists()
    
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
    
    def load_ratings(self, dataset_dir: Path, dataset_size: str) -> pd.DataFrame:
        """
        Load and parse ratings file
        
        Args:
            dataset_dir: Path to dataset directory
            dataset_size: Size identifier for format handling
            
        Returns:
            DataFrame with ratings
        """
        logger.info(f"Loading ratings from {dataset_dir}")
        
        if dataset_size == '100k':
            # MovieLens 100K format: user id | item id | rating | timestamp
            ratings_path = dataset_dir / 'u.data'
            df = pd.read_csv(
                ratings_path,
                sep='\t',
                names=['userId', 'movieId', 'rating', 'timestamp'],
                encoding='latin-1'
            )
        else:
            # Modern MovieLens format
            ratings_path = dataset_dir / 'ratings.csv'
            df = pd.read_csv(ratings_path)
        
        logger.info(f"Loaded {len(df)} ratings")
        return df
    
    def load_movies(self, dataset_dir: Path, dataset_size: str) -> pd.DataFrame:
        """
        Load and parse movies file
        
        Args:
            dataset_dir: Path to dataset directory
            dataset_size: Size identifier for format handling
            
        Returns:
            DataFrame with movie metadata
        """
        logger.info(f"Loading movies from {dataset_dir}")
        
        if dataset_size == '100k':
            # MovieLens 100K format: movie id | movie title | release date | video release date | IMDb URL | genres
            movies_path = dataset_dir / 'u.item'
            df = pd.read_csv(
                movies_path,
                sep='|',
                names=['movieId', 'title', 'release_date', 'video_release_date', 'imdb_url'] + 
                      [f'genre_{i}' for i in range(19)],  # 19 genre columns
                encoding='latin-1'
            )
            # Extract genres from binary columns
            genre_names = ['unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
                          'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
                          'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
            
            def extract_genres(row):
                genres = [genre_names[i] for i in range(19) if row[f'genre_{i}'] == 1]
                return '|'.join(genres) if genres else 'unknown'
            
            df['genres'] = df.apply(extract_genres, axis=1)
            df = df[['movieId', 'title', 'genres', 'release_date']]
        else:
            # Modern MovieLens format
            movies_path = dataset_dir / 'movies.csv'
            df = pd.read_csv(movies_path)
        
        logger.info(f"Loaded {len(df)} movies")
        return df
    
    def transform_to_interactions(
        self,
        ratings_df: pd.DataFrame,
        rating_threshold: float = 3.5,
        min_user_interactions: int = 5
    ) -> pd.DataFrame:
        """
        Transform MovieLens ratings into interactions_df format
        
        Args:
            ratings_df: DataFrame from load_ratings()
            rating_threshold: Ratings >= this are LIKE, < this are DISLIKE
            min_user_interactions: Minimum interactions per user to keep
            
        Returns:
            DataFrame with columns: [user_id, article_id, interaction_type, timestamp, recommendation_strength]
        """
        interactions = []
        
        logger.info("Transforming ratings to interactions...")
        
        for _, row in tqdm(ratings_df.iterrows(), total=len(ratings_df), desc="Processing ratings"):
            user_id = f"U{row['userId']}"  # Prefix to match MIND format
            movie_id = f"M{row['movieId']}"  # Prefix to avoid conflicts
            rating = row['rating']
            timestamp = pd.to_datetime(row['timestamp'], unit='s')
            
            # Convert rating to interaction type
            if rating >= rating_threshold:
                interaction_type = 'LIKE'
                strength = rating  # Use actual rating as strength (3.5-5.0)
            else:
                interaction_type = 'DISLIKE'
                strength = -rating  # Negative strength for dislikes
            
            interactions.append({
                'user_id': user_id,
                'article_id': movie_id,
                'interaction_type': interaction_type,
                'timestamp': timestamp,
                'recommendation_strength': strength
            })
        
        # Create DataFrame
        interactions_df = pd.DataFrame(interactions)
        
        logger.info(f"Created {len(interactions_df)} interactions from ratings")
        
        # Filter users with minimum interactions
        user_counts = interactions_df['user_id'].value_counts()
        valid_users = user_counts[user_counts >= min_user_interactions].index
        interactions_df = interactions_df[interactions_df['user_id'].isin(valid_users)]
        
        logger.info(f"After filtering: {len(interactions_df)} interactions from {len(valid_users)} users")
        
        return interactions_df
    
    def transform_to_articles(self, movies_df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform MovieLens movies into articles_df format
        
        Args:
            movies_df: DataFrame from load_movies()
            
        Returns:
            DataFrame with columns: [article_id, title, full_text, category, published_at]
        """
        # Create full_text by combining title and genres
        movies_df['full_text'] = (
            movies_df['title'] + '. Genres: ' + movies_df['genres'].fillna('Unknown')
        )
        
        # Extract primary genre as category
        movies_df['category'] = movies_df['genres'].apply(
            lambda x: x.split('|')[0] if pd.notna(x) and x else 'Unknown'
        )
        
        # Create articles_df in expected format
        articles_df = pd.DataFrame({
            'article_id': 'M' + movies_df['movieId'].astype(str),  # Prefix with M
            'title': movies_df['title'],
            'full_text': movies_df['full_text'],
            'category': movies_df['category'],
            'subcategory': movies_df['genres'].fillna(''),
            'url': '',  # MovieLens doesn't have URLs
            'published_at': pd.NaT  # MovieLens doesn't have publish dates
        })
        
        logger.info(f"Transformed {len(articles_df)} movies to articles format")
        
        return articles_df
    
    def load_and_transform(
        self,
        dataset_size: str = '100k',
        rating_threshold: float = 3.5,
        min_user_interactions: int = 5
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Complete pipeline: download, load, and transform MovieLens dataset
        
        Args:
            dataset_size: '100k', '1m', '10m', '25m', or 'latest-small'
            rating_threshold: Ratings >= this are LIKE, < this are DISLIKE
            min_user_interactions: Minimum interactions per user
            
        Returns:
            Tuple of (interactions_df, articles_df) ready for evaluation pipeline
        """
        # Download and extract
        dataset_dir = self.download_dataset(dataset_size)
        
        # Load raw data
        ratings_df = self.load_ratings(dataset_dir, dataset_size)
        movies_df = self.load_movies(dataset_dir, dataset_size)
        
        # Transform to pipeline format
        interactions_df = self.transform_to_interactions(
            ratings_df,
            rating_threshold=rating_threshold,
            min_user_interactions=min_user_interactions
        )
        
        articles_df = self.transform_to_articles(movies_df)
        
        # Filter articles to only those with interactions
        movie_ids_in_interactions = set(interactions_df['article_id'].unique())
        articles_df = articles_df[articles_df['article_id'].isin(movie_ids_in_interactions)]
        
        logger.info(f"\n=== MovieLens Dataset Summary ===")
        logger.info(f"Total movies: {len(articles_df)}")
        logger.info(f"Total users: {interactions_df['user_id'].nunique()}")
        logger.info(f"Total interactions: {len(interactions_df)}")
        logger.info(f"Interaction types: {interactions_df['interaction_type'].value_counts().to_dict()}")
        logger.info(f"Avg interactions per user: {len(interactions_df) / interactions_df['user_id'].nunique():.2f}")
        logger.info(f"Rating distribution: {interactions_df['recommendation_strength'].describe()}")
        
        return interactions_df, articles_df


def test_movielens_loader():
    """Test function to verify MovieLens dataset loading"""
    logger.setLevel(logging.INFO)
    logging.basicConfig(level=logging.INFO)
    
    # Initialize loader
    loader = MovieLensDatasetLoader(data_dir='./data/movielens')
    
    # Load MovieLens 100K (fastest for testing)
    interactions_df, articles_df = loader.load_and_transform(
        dataset_size='100k',
        rating_threshold=3.5,
        min_user_interactions=5
    )
    
    # Display sample data
    print("\n=== Sample Interactions ===")
    print(interactions_df.head(10))
    print(f"\nInteractions shape: {interactions_df.shape}")
    print(f"Columns: {interactions_df.columns.tolist()}")
    
    print("\n=== Sample Movies (Articles) ===")
    print(articles_df.head(10))
    print(f"\nArticles shape: {articles_df.shape}")
    print(f"Columns: {articles_df.columns.tolist()}")
    
    # Check data quality
    print("\n=== Data Quality Checks ===")
    print(f"Missing values in interactions: {interactions_df.isnull().sum().sum()}")
    print(f"Missing values in articles: {articles_df.isnull().sum().sum()}")
    print(f"Users with >20 interactions: {(interactions_df['user_id'].value_counts() > 20).sum()}")
    print(f"Rating distribution:\n{interactions_df['recommendation_strength'].value_counts().sort_index()}")
    
    return interactions_df, articles_df


if __name__ == '__main__':
    # Run test when script is executed directly
    test_movielens_loader()
