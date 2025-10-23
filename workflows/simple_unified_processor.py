#!/usr/bin/env python3
"""
UNIFIED ROUND PROCESSOR: Config-driven DataFrame pipeline
Works for any round (1, 2, 3, ...) based on configuration.
All parameters come from config.yaml - no hardcoding.
"""

import sys
import os
import logging
from pathlib import Path
import pandas as pd
import yaml

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processing.dataframe_core import (
    load_source_data_as_df, load_source_data_with_structure,
    add_sampled_columns, apply_template_to_df, df_to_api_requests,
    results_to_df, merge_results_with_source
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_unified_pipeline(round_name: str = None, config_path: str = 'config.yaml'):
    """
    Run any round of the pipeline based on configuration.
    
    Args:
        round_name: Name of round to run (e.g., 'round_1', 'round_2'). 
                   If None, runs all rounds sequentially.
        config_path: Path to configuration file
    
    Returns:
        List of generated batch files or validated DataFrame
    """
    logger.info(f"=== Starting Unified Pipeline (Round: {round_name or 'all'}) ===")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create config-based output directory
    config_name = Path(config_path).stem  # Extract config name (e.g., "config_mcq" -> "mcq")
    if config_name.startswith('config_'):
        config_name = config_name[7:]  # Remove "config_" prefix -> "mcq"
    
    base_output_dir = f"outputs/{config_name}"
    Path(base_output_dir).mkdir(parents=True, exist_ok=True)
    logger.info(f"📁 Using output directory: {base_output_dir}")
    
    # Determine which rounds to run
    if round_name:
        rounds_to_run = [round_name]
    else:
        # Run all rounds defined in config
        rounds_to_run = [k for k in config['data_gen_procedures'].keys() if k.startswith('round_')]
        rounds_to_run.sort()  # Ensure order: round_1, round_2, etc.
    
    previous_output = None
    
    for current_round in rounds_to_run:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {current_round}")
        logger.info(f"{'='*60}")
        
        round_config = config['data_gen_procedures'].get(current_round, {})
        if not round_config:
            logger.warning(f"No configuration found for {current_round}")
            continue
        
        # Step 1: Load data (auto-detects text vs parquet)
        df = load_data_for_round(config, current_round, previous_output, base_output_dir)
        
        # Step 2: Add variables if specified
        variable_paths = round_config.get('variable_paths', [])
        if variable_paths:
            variable_configs = {Path(p).stem: p for p in variable_paths}
            df = add_sampled_columns(df, variable_configs)
            logger.info(f"✅ Added {len(variable_configs)} variable columns")
        
        # Step 3: Apply prompt template
        prompt_name = round_config.get('prompt_name')
        if prompt_name:
            template_path = round_config.get('prompt_template', f"prompts/{prompt_name}.py")
            df = apply_template_to_df(df, template_path)
            logger.info(f"✅ Applied template '{prompt_name}'")
        
        # Step 4: Validation (if configured)
        validation_config = round_config.get('validation', {})
        if validation_config.get('enabled'):
            df = apply_validation(df, validation_config)
        
        # Step 5: Generate API batch requests
        # Get parameters from config (no hardcoding!)
        model_name = round_config.get('model', config.get('teacher_model'))
        tokens_per_part = round_config.get('tokens_per_part', 
                                          config['input_data_metadata'].get('tokens_per_part', 5_000_000))
        api_type = round_config.get('api_type', config.get('api_type', 'vertex'))
        output_dir = round_config.get('output_dir', base_output_dir)  # Use config-based directory
        base_name = round_config.get('base_name', f'{current_round}_requests')
        generation_config = round_config.get('generation_config', config.get('generation_config'))
        
        saved_files = df_to_api_requests(
            df,
            model_name=model_name,
            api_type=api_type,
            max_tokens_per_part=tokens_per_part,
            output_dir=output_dir,
            base_name=base_name,
            generation_config=generation_config
        )
        
        logger.info(f"✅ Generated {len(saved_files)} batch files")
        
        # Save output for next round
        output_path = Path(output_dir) / f'{current_round}_output.parquet'
        df.to_parquet(output_path, index=False)
        logger.info(f"💾 Saved {current_round} output to {output_path}")
        
        previous_output = output_path
    
    logger.info("\n=== Unified Pipeline Complete ===")
    return saved_files if round_name else previous_output


def load_data_for_round(config: dict, round_name: str, previous_output: Path = None, base_output_dir: str = "outputs") -> pd.DataFrame:
    """
    Load data for a specific round, using either configured input or previous round's output.
    
    Args:
        config: Full configuration dictionary
        round_name: Current round name (e.g., 'round_1', 'round_2')
        previous_output: Path to previous round's output (if any)
        base_output_dir: Base output directory for this config (e.g., "outputs/mcq")
    
    Returns:
        DataFrame with loaded data
    """
    round_config = config['data_gen_procedures'][round_name]
    
    # Check if this round has explicit input configuration
    if 'input_path' in round_config:
        # Use explicitly configured input
        input_path = round_config['input_path']
        logger.info(f"Loading from configured path: {input_path}")
    elif round_name == 'round_1':
        # First round: use input_data_metadata
        input_meta = config['input_data_metadata']
        input_path = input_meta['path']
        logger.info(f"Loading Round 1 input from: {input_path}")
    elif previous_output:
        # Subsequent rounds: use previous round's output
        input_path = str(previous_output)
        logger.info(f"Loading from previous round output: {input_path}")
    else:
        # Try multiple fallbacks for finding input data
        # 1. Try to find existing output from previous round in config-based directory
        round_num = int(round_name.split('_')[1])
        prev_round = f'round_{round_num - 1}'
        expected_output = Path(base_output_dir) / f'{prev_round}_output.parquet'
        if expected_output.exists():
            input_path = str(expected_output)
            logger.info(f"Loading from found previous output: {input_path}")
        # 2. If starting from a later round, check if input_data_metadata path exists
        elif 'input_data_metadata' in config and 'path' in config['input_data_metadata']:
            input_path = config['input_data_metadata']['path']
            logger.info(f"Loading from input_data_metadata path: {input_path}")
        else:
            raise ValueError(f"No input specified for {round_name} and no previous output found")
    
    # Load with appropriate parameters
    # Get chunk_size from round config or input_data_metadata
    chunk_size = round_config.get('chunk_size', 
                                 config['input_data_metadata'].get('chunk_size', 10000))
    
    # Get preserve_structure from round config or detect automatically
    preserve_structure = round_config.get('preserve_structure', 'auto')
    
    # Load using the unified loader (handles both text and parquet)
    input_path = Path(input_path)
    
    if preserve_structure == 'auto':
        # Auto-detect structure preservation need
        if input_path.is_dir():
            subdirs = [d for d in input_path.iterdir() if d.is_dir()]
            if subdirs:
                # Check if subdirectories contain data
                for subdir in subdirs[:3]:
                    if list(subdir.rglob('*')):
                        preserve_structure = True
                        logger.info("📁 Auto-detected subdirectory structure")
                        break
                else:
                    preserve_structure = False
            else:
                preserve_structure = False
        else:
            preserve_structure = False
    
    # Load data (automatically handles text vs parquet)
    if preserve_structure and input_path.is_dir():
        df = load_source_data_with_structure(input_path, chunk_size=chunk_size)
        # Save structure info for later rounds if needed
        if round_name == 'round_1':
            structure_path = Path(base_output_dir) / 'source_with_structure.jsonl'
            df.to_json(str(structure_path), orient='records', lines=True)
            logger.info(f"💾 Saved source structure for subsequent rounds: {structure_path}")
    else:
        # Ensure we pass string path to load_source_data_as_df
        df = load_source_data_as_df(str(input_path), chunk_size=chunk_size)
    
    # Apply sampling if configured
    max_samples = round_config.get('max_samples', 
                                  config['input_data_metadata'].get('max_samples'))
    if max_samples:
        original_len = len(df)
        df = df.head(max_samples)
        logger.info(f"📊 Sampled {len(df)}/{original_len} rows (max_samples={max_samples})")
    
    # Log stats
    if 'source_dir' in df.columns:
        logger.info(f"✅ Loaded {len(df)} rows from {df['source_dir'].nunique()} directories")
    else:
        logger.info(f"✅ Loaded {len(df)} rows")
    
    return df


def apply_validation(df: pd.DataFrame, validation_config: dict) -> pd.DataFrame:
    """
    Apply validation based on configuration.
    
    Args:
        df: Input DataFrame
        validation_config: Validation configuration from config.yaml
    
    Returns:
        DataFrame with validation applied (may be filtered or marked)
    """
    strategy = validation_config.get('strategy', 'exact_match')
    compare_fields = validation_config.get('compare_fields', {})
    filter_mode = validation_config.get('filter', 'all')
    
    if not compare_fields:
        logger.warning("No compare_fields specified for validation")
        return df
    
    predicted_field = compare_fields.get('predicted', 'model_answer')
    ground_truth_field = compare_fields.get('ground_truth', 'answer')
    
    # Check if fields exist
    if predicted_field not in df.columns or ground_truth_field not in df.columns:
        logger.warning(f"Validation fields not found: {predicted_field} or {ground_truth_field}")
        return df
    
    # Apply validation strategy
    if strategy == 'exact_match':
        df['is_valid'] = df[predicted_field] == df[ground_truth_field]
    elif strategy == 'case_insensitive':
        df['is_valid'] = df[predicted_field].str.lower() == df[ground_truth_field].str.lower()
    else:
        logger.warning(f"Unknown validation strategy: {strategy}")
        df['is_valid'] = True
    
    # Calculate stats
    total = len(df)
    valid = df['is_valid'].sum()
    accuracy = (valid / total * 100) if total > 0 else 0
    
    logger.info(f"📊 Validation Results:")
    logger.info(f"   Strategy: {strategy}")
    logger.info(f"   Total: {total}, Valid: {valid}, Accuracy: {accuracy:.1f}%")
    
    # Apply filtering based on configuration
    if filter_mode == 'correct_only':
        original_len = len(df)
        df = df[df['is_valid']].copy()
        logger.info(f"   Filtered: {original_len} → {len(df)} rows (keeping correct only)")
    elif filter_mode == 'all':
        logger.info(f"   Keeping all {len(df)} rows with is_valid column")
    
    return df


def main():
    """Main entry point with CLI argument support."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Unified config-driven processor')
    parser.add_argument('--round', type=str, help='Specific round to run (e.g., round_1, round_2)')
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file path')
    
    args = parser.parse_args()
    
    # Run the pipeline
    run_unified_pipeline(round_name=args.round, config_path=args.config)


if __name__ == "__main__":
    main()