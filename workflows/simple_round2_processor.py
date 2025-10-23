#!/usr/bin/env python3
"""
SIMPLE ROUND 2 PROCESSOR: DataFrame-Based Evaluation Pipeline
Replaces complex run_round2_processor.py with ~25 lines of DataFrame operations.
"""

import sys
import os
import logging
import argparse
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processing.dataframe_core import (
    load_source_data_as_df, results_to_df, merge_results_with_source,
    apply_template_to_df, df_to_api_requests
)
from processing.dataset_formatter import convert_with_template
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_simple_round2_pipeline(
    source_data_path: str,
    results_jsonl_path: str,
    template_name: str = "grounding_evaluation",
    template_path: str = "prompts/grounding_evaluation.py",
    output_prefix: str = "round2_eval",
    save_parquet: bool = False,
    parquet_format: str = "standard"
):
    """
    Run simplified Round 2 evaluation pipeline using DataFrame operations.
    ~25 lines vs ~200 lines in original.
    """
    logger.info("=== Starting Simple DataFrame-Based Round 2 Pipeline ===")
    
    # Step 1: Load source data and results → DataFrames
    # Check if we have structure-preserved source data
    structure_source = Path('outputs/source_with_structure.jsonl')
    if structure_source.exists():
        logger.info("📁 Found structure-preserved source data")
        source_df = pd.read_json(structure_source, lines=True)
    else:
        source_df = load_source_data_as_df(source_data_path)
    
    results_df = results_to_df(results_jsonl_path)
    logger.info(f"✅ Loaded {len(source_df)} source chunks, {len(results_df)} results")
    
    # Step 2: Merge source with results → Combined DataFrame
    merged_df = merge_results_with_source(source_df, results_df)
    logger.info(f"✅ Merged data: {len(merged_df)} rows for evaluation")
    
    # Step 3: Apply evaluation template → DataFrame with eval prompts
    merged_df = apply_template_to_df(merged_df, template_path)
    logger.info(f"✅ Applied {template_name} template")
    
    # Step 4: Convert to API requests → JSONL files
    # Load config to get model name
    import yaml
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Filter to only rows that have both question and answer from Round 1
    eval_df = merged_df[(merged_df['question'].notna()) & (merged_df['comprehensive_answer'].notna())]
    logger.info(f"Filtered to {len(eval_df)} rows with complete Q&A results for evaluation")
    
    # Use tokens_per_part from config if specified, otherwise use default
    tokens_per_part = config['input_data_metadata'].get('tokens_per_part', 5_000_000)
    saved_files = df_to_api_requests(eval_df, 
                                    model_name=config['teacher_model'],
                                    max_tokens_per_part=tokens_per_part)
    logger.info(f"✅ Generated {len(saved_files)} evaluation batch files: {saved_files}")
    
    # Optional: Save to parquet files (split by source_dir if structure preserved)
    # To disable structure-aware output, comment out this block
    if save_parquet and 'source_dir' in merged_df.columns:
        logger.info("📁 Saving structure-preserved parquet files...")
        output_base = Path('outputs/dataset')
        
        for source_dir, group in merged_df.groupby('source_dir'):
            # Select essential columns based on what's available
            essential_cols = ['row_id', 'text']
            # Add result columns if they exist
            for col in ['question', 'answer', 'instruction', 'grounded_answer']:
                if col in group.columns:
                    essential_cols.append(col)
            
            final_df = group[essential_cols].copy()
            
            # Create output directory matching source structure
            output_dir = output_base / source_dir
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save parquet
            output_path = output_dir / f'{output_prefix}.parquet'
            final_df.to_parquet(output_path, index=False)
            logger.info(f"  💾 Saved {len(final_df)} rows to {output_path}")
        
        logger.info(f"✅ Structure-preserved output saved to {output_base}/")
    elif save_parquet:
        # Save single parquet file if no structure
        output_path = Path(f'outputs/{output_prefix}.parquet')
        merged_df.to_parquet(output_path, index=False)
        logger.info(f"💾 Saved {len(merged_df)} rows to {output_path}")
    
    logger.info("=== Simple Round 2 Pipeline Complete ===")
    return saved_files


def main():
    parser = argparse.ArgumentParser(description='Simple Round 2 DataFrame-based processor')
    parser.add_argument('--source-data', required=True, help='Source data directory')
    parser.add_argument('--results', required=True, help='Results JSONL file from Round 1')
    parser.add_argument('--template', default='grounding_evaluation', help='Template name')
    parser.add_argument('--template-path', default='prompts/grounding_evaluation.py', help='Template file path')
    parser.add_argument('--output-prefix', default='round2_eval', help='Output file prefix')
    parser.add_argument('--save-parquet', action='store_true', help='Save results to parquet files')
    parser.add_argument('--parquet-format', default='standard', help='Parquet output format (standard/harmony)')
    
    args = parser.parse_args()
    
    run_simple_round2_pipeline(
        source_data_path=args.source_data,
        results_jsonl_path=args.results,
        template_name=args.template,
        template_path=args.template_path,
        output_prefix=args.output_prefix,
        save_parquet=args.save_parquet,
        parquet_format=args.parquet_format
    )


if __name__ == "__main__":
    main()