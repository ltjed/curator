#!/usr/bin/env python3
"""
SIMPLE ROUND 1 PROCESSOR: DataFrame-Based Pipeline
Replaces complex run_round1_processor.py with ~30 lines of DataFrame operations.
"""

import sys
import os
import logging
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processing.dataframe_core import (
    load_source_data_as_df, load_source_data_with_structure,
    add_sampled_columns, apply_template_to_df, df_to_api_requests
)
from utils.config import load_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_simple_round1_pipeline():
    """
    Run simplified Round 1 pipeline using DataFrame operations.
    ~30 lines vs ~250 lines in original.
    """
    logger.info("=== Starting Simple DataFrame-Based Round 1 Pipeline ===")
    
    # Load configuration
    config = load_config()
    
    # Extract config parameters
    input_path = config['input_data_metadata']['path']
    chunk_size = config['input_data_metadata']['chunk_size']
    round_1_config = config['data_gen_procedures']['round_1']
    prompt_name = round_1_config['prompt_name']
    variable_paths = round_1_config.get('variable_paths', [])
    
    logger.info(f"Processing data from: {input_path}")
    logger.info(f"Template: {prompt_name}, Variables: {len(variable_paths)} files")
    
    # Step 1: Load and chunk data → DataFrame  
    # Use the configured path directly
    test_path = input_path
    data_path = Path(test_path)
    
    # Auto-detect if we should preserve structure (has subdirectories with data)
    # To disable structure preservation, comment out this block and use load_source_data_as_df directly
    has_subdirs = False
    if data_path.exists() and data_path.is_dir():
        # Check if there are subdirectories (not just files)
        subdirs = [d for d in data_path.iterdir() if d.is_dir()]
        if subdirs:
            # Check if subdirectories contain data files (not empty)
            for subdir in subdirs[:3]:  # Check first 3 subdirs as sample
                # Check for any supported file types in the subdirectory
                if (list(subdir.rglob('*.txt')) or list(subdir.rglob('*.md')) or 
                    list(subdir.rglob('*.json')) or list(subdir.rglob('*.jsonl')) or
                    list(subdir.rglob('*.gz')) or list(subdir.rglob('*.html'))):
                    has_subdirs = True
                    break
    
    if has_subdirs:
        logger.info(f"📁 Detected subdirectory structure - will preserve it in output")
        df = load_source_data_with_structure(test_path, chunk_size=chunk_size, 
                                            file_extensions=['.txt', '.md', '.json', '.jsonl', '.gz', '.pdf', '.html'])
        # Save source with structure for Round 2 processing
        df.to_json('outputs/source_with_structure.jsonl', orient='records', lines=True)
        logger.info(f"💾 Saved source data with structure to outputs/source_with_structure.jsonl")
    else:
        logger.info(f"📄 Processing flat directory structure")
        df = load_source_data_as_df(test_path, chunk_size=chunk_size, 
                                   file_extensions=['.txt', '.md', '.json', '.jsonl', '.gz', '.pdf', '.html'])
    
    # Apply max_samples limit if specified
    max_samples = config['input_data_metadata'].get('max_samples')
    if max_samples:
        df = df.head(max_samples)
        logger.info(f"✅ Limited to {max_samples} samples for testing")
    
    # Log loading stats
    if 'source_dir' in df.columns:
        logger.info(f"✅ Loaded {len(df)} chunks from {df['source_dir'].nunique()} directories, {df['source_file'].nunique()} files")
    else:
        logger.info(f"✅ Loaded {len(df)} chunks from {df['source_file'].nunique()} files")
    
    # Step 2: Add sampled variables → Enhanced DataFrame  
    if variable_paths:
        variable_configs = {Path(p).stem: p for p in variable_paths}
        df = add_sampled_columns(df, variable_configs)
        logger.info(f"✅ Added {len(variable_configs)} variable columns")
    
    # Step 3: Apply template → DataFrame with prompts
    template_path = f"prompts/{prompt_name}.py"
    df = apply_template_to_df(df, template_path)
    logger.info(f"✅ Applied template, {len(df)} prompts generated")
    
    # Step 4: Convert to API requests → JSONL files
    # Use tokens_per_part from config if specified, otherwise use default
    tokens_per_part = config['input_data_metadata'].get('tokens_per_part', 5_000_000)
    logger.info(f"Using max_tokens_per_part: {tokens_per_part:,} (from config: {tokens_per_part == config['input_data_metadata'].get('tokens_per_part')})")
    saved_files = df_to_api_requests(df, 
                                    model_name=config['teacher_model'],
                                    max_tokens_per_part=tokens_per_part)
    logger.info(f"✅ Generated {len(saved_files)} API batch files: {saved_files}")
    
    logger.info("=== Simple Round 1 Pipeline Complete ===")
    return saved_files


if __name__ == "__main__":
    run_simple_round1_pipeline()