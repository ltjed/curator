#!/usr/bin/env python3
"""
Post-process extracted API results while preserving directory structure.
Takes extracted results from API and merges with source DataFrame, then splits by source_dir.

Usage:
    # After Round 1 API processing
    python3 workflows/post_process_with_structure.py \
        --extracted outputs/round1_results.extracted.jsonl \
        --source-parquet outputs/round_1_output.parquet \
        --output-dir outputs/dataset/round1 \
        --has-branching true

    # After Round 2 API processing
    python3 workflows/post_process_with_structure.py \
        --extracted outputs/round2_results.extracted.jsonl \
        --source-parquet outputs/round_2_output.parquet \
        --output-dir outputs/dataset/round2 \
        --has-branching false
"""

import sys
import os
import argparse
import logging
from pathlib import Path
import pandas as pd
import yaml

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processing.dataframe_core import (
    results_to_df,
    merge_results_with_source
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def auto_detect_file_paths(config_path: str, extracted_path: str, source_parquet_path: str, output_dir: str):
    """
    Auto-detect file paths based on config-based directory structure.
    
    Args:
        config_path: Path to config file (e.g., config_mcq.yaml)
        extracted_path: Original extracted path (might be in wrong directory)
        source_parquet_path: Original source parquet path (might be in wrong directory)  
        output_dir: Original output directory
        
    Returns:
        Tuple of (detected_extracted_path, detected_source_path, detected_output_dir)
    """
    import json
    import time
    
    # Extract config name for directory detection
    config_name = Path(config_path).stem
    if config_name.startswith('config_'):
        config_name = config_name[7:]  # Remove "config_" prefix
    
    expected_config_dir = Path(f"outputs/{config_name}")
    
    # Auto-detect paths if they're still using defaults
    detected_extracted = extracted_path
    detected_source = source_parquet_path
    detected_output = output_dir
    
    if expected_config_dir.exists():
        # Look for recent extracted files in config directory
        if 'outputs/' == Path(extracted_path).parts[0] and len(Path(extracted_path).parts) == 2:
            # Default path like "outputs/batch_results.extracted.jsonl"
            potential_extracted = list(expected_config_dir.glob("*extracted*.jsonl"))
            if potential_extracted:
                # Use the most recent one
                most_recent = max(potential_extracted, key=lambda p: p.stat().st_mtime)
                detected_extracted = str(most_recent)
                logger.info(f"✅ Auto-detected extracted file: {detected_extracted}")
        
        # Look for parquet files in config directory
        if 'outputs/' == Path(source_parquet_path).parts[0] and len(Path(source_parquet_path).parts) == 2:
            # Default path like "outputs/round_2_output.parquet"
            filename = Path(source_parquet_path).name
            potential_parquet = expected_config_dir / filename
            if potential_parquet.exists():
                detected_source = str(potential_parquet)
                logger.info(f"✅ Auto-detected source parquet: {detected_source}")
        
        # Update output directory to config-based
        if output_dir == 'outputs/dataset':
            detected_output = f"{expected_config_dir}/dataset"
            logger.info(f"✅ Auto-detected output dir: {detected_output}")
    
    return detected_extracted, detected_source, detected_output


def load_source_parquet(source_path: Path) -> pd.DataFrame:
    """
    Load source parquet file that was saved before API upload.
    This is the DataFrame that was used to generate API requests.
    
    Args:
        source_path: Path to source parquet file (e.g., outputs/round_1_output.parquet)
    
    Returns:
        DataFrame with all source data including source_dir if present
    """
    if not source_path.exists():
        raise ValueError(f"Source parquet file not found: {source_path}")
    
    logger.info(f"📦 Loading source parquet: {source_path}")
    df = pd.read_parquet(source_path)
    logger.info(f"  Loaded {len(df)} rows")
    
    if 'source_dir' in df.columns:
        unique_dirs = df['source_dir'].nunique()
        logger.info(f"  Found {unique_dirs} source directories in data")
    
    return df


def apply_validation(df: pd.DataFrame, validation_config: dict) -> pd.DataFrame:
    """
    Reminder to apply validation filters based on config.
    Claude should interpret filter expressions and apply them before running post_process.
    
    Args:
        df: Merged DataFrame with model predictions and ground truth
        validation_config: Validation settings from config.yaml
        
    Returns:
        DataFrame (currently unfiltered - filtering should be done manually)
    """
    if not validation_config or not validation_config.get('enabled'):
        logger.info("Validation not enabled in config")
        return df
    
    # Print reminder about filters
    logger.warning("=" * 60)
    logger.warning("REMINDER: Filters should be applied before post-processing!")
    logger.warning("Found the following filters in config:")
    
    for key, value in validation_config.items():
        if key.startswith('filter_'):
            logger.warning(f"  {key}: {value}")
    
    logger.warning("Please apply these filters using pandas before running post_process_with_structure.py")
    logger.warning("=" * 60)
    
    # For now, just return the DataFrame unmodified
    # In practice, Claude should apply filters before calling this script
    return df


def split_by_source_dir(df: pd.DataFrame, output_dir: Path):
    """
    Split DataFrame by source_dir and save each as separate parquet file.
    
    Args:
        df: DataFrame with source_dir column
        output_dir: Base output directory
    """
    if 'source_dir' not in df.columns:
        logger.warning("No source_dir column found - saving as single file")
        output_path = output_dir / 'processed.parquet'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        logger.info(f"💾 Saved {len(df)} rows to {output_path}")
        return
    
    # Group by source_dir and save each group
    groups = df.groupby('source_dir')
    logger.info(f"📂 Splitting into {len(groups)} directories")
    
    for source_dir, group_df in groups:
        # Create output subdirectory
        subdir_path = output_dir / source_dir
        subdir_path.mkdir(parents=True, exist_ok=True)
        
        # Save parquet file
        output_path = subdir_path / 'processed.parquet'
        group_df.to_parquet(output_path, index=False)
        logger.info(f"  💾 Saved {len(group_df)} rows to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Post-process API results with structure preservation')
    parser.add_argument('--extracted', required=True, help='Path to extracted results JSONL from API')
    parser.add_argument('--source-parquet', required=True, help='Path to source parquet file (e.g., round_1_output.parquet)')
    parser.add_argument('--output-dir', default='outputs/dataset', help='Output directory for split parquet files')
    parser.add_argument('--has-branching', default='false', 
                       choices=['true', 'false'], 
                       help='Whether extraction created branching (list mode)')
    parser.add_argument('--split-output', action='store_true',
                       help='Split output by source_dir into separate parquet files')
    parser.add_argument('--config', default='config.yaml',
                       help='Config file to read validation settings from')
    parser.add_argument('--round', help='Round name to get validation config (e.g., round_2)')
    
    args = parser.parse_args()
    
    # Auto-detect file paths based on config-based directory structure
    detected_extracted, detected_source, detected_output = auto_detect_file_paths(
        args.config, args.extracted, args.source_parquet, args.output_dir
    )
    
    # Use detected paths
    args.extracted = detected_extracted
    args.source_parquet = detected_source  
    args.output_dir = detected_output
    
    # Convert string to boolean
    has_branching = args.has_branching.lower() == 'true'
    
    # Load validation config if specified
    validation_config = None
    if args.round and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
            if 'data_gen_procedures' in config and args.round in config['data_gen_procedures']:
                round_config = config['data_gen_procedures'][args.round]
                validation_config = round_config.get('validation')
                if validation_config:
                    logger.info(f"📋 Loaded validation config for {args.round}")
    
    logger.info("=" * 60)
    logger.info("Post-Processing API Results with Structure Preservation")
    logger.info("=" * 60)
    
    # Step 1: Load source parquet (the DataFrame used for API requests)
    source_path = Path(args.source_parquet)
    logger.info(f"Loading source parquet: {source_path}")
    source_df = load_source_parquet(source_path)
    logger.info(f"✅ Loaded {len(source_df)} source rows")
    
    # Step 2: Load extracted results from API
    logger.info(f"Loading API results: {args.extracted}")
    results_df = results_to_df(args.extracted)
    logger.info(f"✅ Loaded {len(results_df)} result rows")
    
    # Step 3: Merge with appropriate strategy
    logger.info(f"Merging with has_branching={has_branching}")
    merged_df = merge_results_with_source(source_df, results_df, has_branching=has_branching)
    logger.info(f"✅ Merged: {len(merged_df)} rows")
    
    # Step 4: Apply validation if configured
    if validation_config:
        logger.info("Applying validation filtering...")
        merged_df = apply_validation(merged_df, validation_config)
        logger.info(f"After validation: {len(merged_df)} rows")
    
    # Step 5: Save the merged output for next round
    # Overwrite the source parquet with merged results so next round can use it
    merged_output_path = source_path  # Same path, but now with merged results
    merged_df.to_parquet(merged_output_path, index=False)
    logger.info(f"💾 Saved merged results to {merged_output_path} (for next round)")
    
    # Step 6: Split by source_dir and save (if structure present)
    if 'source_dir' in merged_df.columns and args.split_output:
        output_dir = Path(args.output_dir)
        logger.info(f"Splitting by source_dir to: {output_dir}")
        split_by_source_dir(merged_df, output_dir)
        
        # Summary statistics
        logger.info("\n📊 Summary by source directory:")
        for source_dir, count in merged_df['source_dir'].value_counts().items():
            logger.info(f"  {source_dir}: {count} rows")
    elif args.split_output:
        logger.info("No source_dir column found - skipping split output")
    
    logger.info("\n✅ Post-processing complete!")


if __name__ == "__main__":
    main()