#!/usr/bin/env python3
"""
Core DataFrame Functions for curator Pipeline

This module provides the essential DataFrame-based operations that replace
the complex chunking, streaming, and templating systems.

Functions:
- load_source_data_as_df(): Load and chunk text files into DataFrame (recursive)
- load_source_data_with_structure(): Load from subdirectories with structure tracking
- add_sampled_columns(): Add sampled variables as DataFrame columns  
- apply_template_to_df(): Apply prompt templates to DataFrame rows
"""

import pandas as pd
import random
import yaml
import json
import importlib.util
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
import logging

logger = logging.getLogger(__name__)


def load_source_data_as_df(
    directory: Union[str, Path], 
    chunk_size: Optional[int] = 10000,
    file_extensions: List[str] = ['.txt', '.md', '.json', '.pdf', '.html', '.gz', '.parquet']
) -> pd.DataFrame:
    """
    Load all text/document/parquet files from directory and optionally chunk them into a DataFrame.
    Supports text files, PDFs, HTML, gzipped JSONL files, and parquet files.
    Replaces: index_data_chunks.py + stream_chunk_content.py
    
    Args:
        directory: Path to directory containing source files (or glob pattern)
        chunk_size: Maximum characters per chunk (default 10000). If None, no chunking.
                   For parquet files, chunking is not applied.
        file_extensions: List of file extensions to process
        
    Returns:
        DataFrame with columns: [row_id, source_file, chunk_index, text, char_count]
        For parquet: Preserves original columns, ensures 'row_id' and 'text' exist
        Note: If source data has 'id' field (e.g., from JSONL), it's prepended to text as "[ID: <id>]"
    """
    from glob import glob
    
    # Handle glob patterns and single files
    if isinstance(directory, str):
        if '*' in directory:
            # Glob pattern
            paths = [Path(p) for p in glob(directory, recursive=True)]
            if not paths:
                raise ValueError(f"No files matching pattern: {directory}")
            # For glob patterns, load each file individually
            dfs = []
            for path in paths:
                if path.is_file() and path.suffix in file_extensions:
                    if path.suffix == '.parquet':
                        df = pd.read_parquet(path)
                        if 'row_id' not in df.columns:
                            df['row_id'] = [f"row_{i:08d}" for i in range(len(df))]
                        if 'source_file' not in df.columns:
                            df['source_file'] = str(path.name)
                        dfs.append(df)
            if dfs:
                return pd.concat(dfs, ignore_index=True)
            else:
                raise ValueError(f"No files found matching pattern: {directory}")
        
        # Check if it's a single file
        path = Path(directory)
        if path.is_file():
            if path.suffix == '.parquet':
                # Load single parquet file
                df = pd.read_parquet(path)
                if 'row_id' not in df.columns:
                    df['row_id'] = [f"row_{i:08d}" for i in range(len(df))]
                if 'source_file' not in df.columns:
                    df['source_file'] = str(path.name)
                if 'chunk_index' not in df.columns:
                    df['chunk_index'] = 0
                if 'char_count' not in df.columns and 'text' in df.columns:
                    df['char_count'] = df['text'].str.len()
                return df
            elif path.suffix in file_extensions:
                # Load single text file - use parent directory
                directory = path.parent
            else:
                directory = path
        else:
            directory = path
    
    directory = Path(directory)
    
    # Check if directory contains parquet files
    parquet_files = list(directory.rglob('*.parquet'))
    text_files = []
    for ext in file_extensions:
        if ext != '.parquet':
            text_files.extend(directory.rglob(f'*{ext}'))
    
    # If we have both parquet and text files, process separately and combine
    dfs = []
    
    # Process parquet files
    if parquet_files:
        logger.info(f"Found {len(parquet_files)} parquet files")
        for pq_file in parquet_files:
            df = pd.read_parquet(pq_file)
            # Ensure required columns
            if 'row_id' not in df.columns:
                df['row_id'] = [f"parquet_{i:08d}" for i in range(len(df))]
            if 'source_file' not in df.columns:
                df['source_file'] = str(pq_file.relative_to(directory))
            if 'chunk_index' not in df.columns:
                df['chunk_index'] = 0
            if 'char_count' not in df.columns and 'text' in df.columns:
                df['char_count'] = df['text'].str.len()
            dfs.append(df)
    
    # Process text files (existing logic)
    if text_files:
        rows = []
        logger.info(f"Loading text data from {directory}")
        
        # Helper function to extract text from different file types
        def extract_text_and_id_from_file(file_path: Path) -> Tuple[str, Optional[str]]:
            """Extract text content and optional ID from various file formats
            
            Returns:
                Tuple of (text_content, optional_id)
            """
            suffix = file_path.suffix.lower()
            
            if suffix == '.pdf':
                # Use PyMuPDF for PDF extraction
                try:
                    import fitz  # PyMuPDF
                    doc = fitz.open(str(file_path))
                    text_parts = []
                    for page_num, page in enumerate(doc):
                        page_text = page.get_text()
                        if page_text.strip():
                            text_parts.append(page_text)
                    doc.close()
                    return '\n\n'.join(text_parts), None
                except ImportError:
                    # Fallback to pdfplumber if PyMuPDF not available
                    try:
                        import pdfplumber
                        text_parts = []
                        with pdfplumber.open(file_path) as pdf:
                            for page in pdf.pages:
                                page_text = page.extract_text()
                                if page_text:
                                    text_parts.append(page_text)
                        return '\n\n'.join(text_parts), None
                    except ImportError:
                        # No PDF library available, return empty text
                        logger.warning(f"No PDF library available, skipping {file_path}")
                        return "[PDF file - content extraction requires PyMuPDF or pdfplumber]", None
                    
            elif suffix in ['.html', '.htm']:
                # Use BeautifulSoup for HTML extraction
                from bs4 import BeautifulSoup
                
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    soup = BeautifulSoup(f.read(), 'html.parser')
                    
                    # Remove script and style elements
                    for script in soup(["script", "style"]):
                        script.decompose()
                    
                    # Get text and clean it
                    text = soup.get_text()
                    # Clean up whitespace
                    lines = (line.strip() for line in text.splitlines())
                    chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                    text = '\n'.join(chunk for chunk in chunks if chunk)
                    return text, None  # HTML doesn't have an ID
                    
            elif suffix == '.gz':
                # Handle gzipped files (typically JSONL)
                import gzip
                import json
                with gzip.open(file_path, 'rt', encoding='utf-8') as f:
                    content = f.read()
                    # Try to parse as JSONL and extract both text and id fields
                    try:
                        lines = content.strip().split('\n')
                        texts = []
                        doc_id = None
                        for line in lines:
                            if line.strip():
                                data = json.loads(line)
                                # Extract id field if present
                                if isinstance(data, dict) and 'id' in data:
                                    doc_id = data['id']
                                # Extract text field if it exists
                                if isinstance(data, dict) and 'text' in data:
                                    texts.append(data['text'])
                                else:
                                    texts.append(json.dumps(data))
                        return '\n\n'.join(texts) if texts else content, doc_id
                    except (json.JSONDecodeError, KeyError):
                        # If not JSONL or no text field, return raw content
                        return content, None
            else:
                # Plain text files
                return file_path.read_text(encoding='utf-8', errors='ignore'), None  # Text files don't have an ID
        
        # Find all text files with specified extensions
        for ext in file_extensions:
            if ext == '.parquet':
                continue  # Already handled above
            for file_path in directory.rglob(f'*{ext}'):
                try:
                    # Extract text content and optional ID based on file type
                    text, doc_id = extract_text_and_id_from_file(file_path)
                    
                    # Prepend ID to text if present
                    if doc_id is not None:
                        text = f"[ID: {doc_id}]\n\n{text}"
                    
                    # Handle chunking - apply to all formats now
                    if chunk_size is not None and len(text) > chunk_size:
                        # Chunk the text if it's larger than chunk_size
                        for i in range(0, len(text), chunk_size):
                            chunk_text = text[i:i + chunk_size]
                            row_data = {
                                'source_file': str(file_path.relative_to(directory)),
                                'chunk_index': i // chunk_size,
                                'text': chunk_text,
                                'char_count': len(chunk_text)
                            }
                            # No separate ID field - it's already in the text
                            rows.append(row_data)
                    else:
                        # No chunking or text smaller than chunk_size
                        row_data = {
                            'source_file': str(file_path.relative_to(directory)),
                            'chunk_index': 0,
                            'text': text,
                            'char_count': len(text)
                        }
                        # No separate ID field - it's already in the text
                        rows.append(row_data)
                        
                except Exception as e:
                    logger.error(f"Failed to process {file_path}: {e}")
                    # Fail entire load on error as requested
                    raise
        
        if rows:
            # Create DataFrame from text files
            text_df = pd.DataFrame(rows)
            
            # Add unique row IDs
            text_df['row_id'] = text_df.index.map(lambda x: f"chunk_{x:08d}")
            
            # Reorder columns for clarity - include 'id' if present
            base_columns = ['row_id', 'source_file', 'chunk_index', 'text', 'char_count']
            if 'id' in text_df.columns:
                # Include id column after source_file
                columns = ['row_id', 'source_file', 'id', 'chunk_index', 'text', 'char_count']
            else:
                columns = base_columns
            text_df = text_df[columns]
            dfs.append(text_df)
    
    # Combine all DataFrames
    if not dfs:
        raise ValueError(f"No files found in {directory} with extensions {file_extensions}")
    
    final_df = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
    
    logger.info(f"Loaded {len(final_df)} rows from {final_df['source_file'].nunique() if 'source_file' in final_df.columns else 'unknown'} files")
    return final_df



def load_source_data_with_structure(
    root_dir: Union[str, Path], 
    chunk_size: Optional[int] = 10000,
    file_extensions: List[str] = ['.txt', '.md', '.json', '.jsonl', '.gz', '.pdf', '.html', '.parquet']
) -> pd.DataFrame:
    """
    Load data from all immediate subdirectories, adding source_dir column to track origin.
    Unlike load_source_data_as_df which recursively loads all files, this function
    processes each immediate subdirectory separately and tracks which subdirectory
    each chunk came from. Supports both text and parquet files.
    
    Args:
        root_dir: Path to root directory containing subdirectories
        chunk_size: Maximum characters per chunk (default 10000). If None, no chunking.
                   For parquet files, chunking is not applied.
        file_extensions: List of file extensions to process
        
    Returns:
        DataFrame with columns: [row_id, source_file, source_dir, chunk_index, text, char_count]
        The source_dir column indicates which immediate subdirectory the file came from.
        Row IDs are prefixed with source_dir for uniqueness (e.g., 'subdir1_chunk_00000001')
        For parquet: Preserves original columns and adds source_dir
    """
    all_chunks = []
    
    root_path = Path(root_dir)
    logger.info(f"Loading data from subdirectories of {root_path}")
    
    # Process each immediate subdirectory
    for subdir in sorted(root_path.iterdir()):
        if subdir.is_dir():
            logger.info(f"Processing subdirectory: {subdir.name}")
            
            # Load using existing function (which recursively loads from subdir)
            df = load_source_data_as_df(subdir, chunk_size=chunk_size, file_extensions=file_extensions)
            
            if len(df) > 0:
                # Add source directory tracking
                df['source_dir'] = subdir.name
                
                # Modify row_id to include source_dir for uniqueness
                df['row_id'] = df['source_dir'] + '_' + df['row_id']
                
                all_chunks.append(df)
                logger.info(f"  Loaded {len(df)} chunks from {subdir.name}")
            else:
                logger.warning(f"  No data found in {subdir.name}")
    
    if not all_chunks:
        logger.warning("No data found in any subdirectory")
        return pd.DataFrame()
    
    combined_df = pd.concat(all_chunks, ignore_index=True)
    logger.info(f"Total: {len(combined_df)} chunks from {len(all_chunks)} directories")
    
    # Reorder columns to put source_dir near the beginning
    # Preserve all columns when loading from parquet (for multi-round processing)
    base_cols = ['row_id', 'source_file', 'source_dir', 'chunk_index', 'text', 'char_count']
    if 'id' in combined_df.columns:
        base_cols = ['row_id', 'source_file', 'source_dir', 'id', 'chunk_index', 'text', 'char_count']
    
    # Get all other columns not in base_cols
    other_cols = [col for col in combined_df.columns if col not in base_cols]
    
    # Combine: base columns first, then all others
    cols = base_cols + other_cols
    combined_df = combined_df[[col for col in cols if col in combined_df.columns]]
    
    return combined_df


def add_sampled_columns(
    df: pd.DataFrame, 
    variable_configs: Dict[str, Union[str, Dict]], 
    random_seed: Optional[int] = None
) -> pd.DataFrame:
    """
    Add sampled variable columns to DataFrame.
    Replaces: sample_prompt_variables.py
    
    Args:
        df: Input DataFrame
        variable_configs: Dict mapping variable names to YAML files or lists
        random_seed: Seed for reproducible sampling
        
    Returns:
        DataFrame with additional variable columns
        
    Example:
        variable_configs = {
            'persona': 'variables/persona.yaml',
            'difficulty': ['easy', 'medium', 'hard']
        }
    """
    if random_seed:
        random.seed(random_seed)
    
    df = df.copy()
    
    for var_name, config in variable_configs.items():
        if isinstance(config, str):
            # Load from YAML file
            config_path = Path(config)
            if config_path.exists():
                with open(config_path, 'r') as f:
                    yaml_data = yaml.safe_load(f)
                    if isinstance(yaml_data, dict):
                        # Check for 'values' or 'options' keys
                        if 'values' in yaml_data:
                            options = yaml_data['values']
                        elif 'options' in yaml_data:
                            options = yaml_data['options']
                        else:
                            options = [str(yaml_data)]
                    elif isinstance(yaml_data, list):
                        options = yaml_data
                    else:
                        options = [str(yaml_data)]
            else:
                logger.warning(f"Variable file {config_path} not found, using filename as value")
                options = [config]
        elif isinstance(config, list):
            # Use list directly
            options = config
        else:
            # Single value
            options = [str(config)]
        
        # Sample values for each row
        # Check if sequential sampling is requested
        if isinstance(config, str) and config_path.exists():
            with open(config_path, 'r') as f:
                yaml_data = yaml.safe_load(f)
                if isinstance(yaml_data, dict) and yaml_data.get('sampling_strategy') == 'sequential':
                    # Use sequential/round-robin sampling for even distribution
                    df[var_name] = [options[i % len(options)] for i in range(len(df))]
                    logger.info(f"Added variable '{var_name}' with {len(options)} options (sequential sampling)")
                else:
                    # Use random sampling
                    df[var_name] = [random.choice(options) for _ in range(len(df))]
                    logger.info(f"Added variable '{var_name}' with {len(options)} options (random sampling)")
        else:
            # Use random sampling for non-YAML configs
            df[var_name] = [random.choice(options) for _ in range(len(df))]
            logger.info(f"Added variable '{var_name}' with {len(options)} options")
    
    return df


def apply_template_to_df(
    df: pd.DataFrame, 
    template_path: Union[str, Path],
    prompt_column: str = 'prompt'
) -> pd.DataFrame:
    """
    Apply prompt template to DataFrame rows.
    Replaces: build_filled_prompts.py
    
    Args:
        df: Input DataFrame with all required template variables
        template_path: Path to Python template file
        prompt_column: Name of column to store generated prompts
        
    Returns:
        DataFrame with prompt column added
    """
    template_path = Path(template_path)
    
    # Load template module
    spec = importlib.util.spec_from_file_location("template", template_path)
    template_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(template_module)
    
    # Get template components
    system_prompt = getattr(template_module, 'SYSTEM_PROMPT', '')
    user_prompt_template = getattr(template_module, 'user_prompt', '')
    
    df = df.copy()
    
    def fill_template(row):
        try:
            # Convert row to dict for template formatting
            row_dict = row.to_dict()
            
            # Fill user prompt template
            user_prompt = user_prompt_template.format(**row_dict)
            
            # Combine system and user prompts
            if system_prompt:
                full_prompt = f"System: {system_prompt}\n\nUser: {user_prompt}"
            else:
                full_prompt = user_prompt
                
            return full_prompt
            
        except KeyError as e:
            logger.error(f"Missing template variable {e} in row {row.get('row_id', 'unknown')}")
            return f"ERROR: Missing variable {e}"
        except Exception as e:
            logger.error(f"Template error for row {row.get('row_id', 'unknown')}: {e}")
            return f"ERROR: {e}"
    
    # Apply template to all rows
    df[prompt_column] = df.apply(fill_template, axis=1)
    
    # Log success/failure stats
    error_count = df[prompt_column].str.startswith('ERROR:').sum()
    success_count = len(df) - error_count
    
    logger.info(f"Template applied: {success_count} success, {error_count} errors")
    
    return df


def df_to_api_requests(
    df: pd.DataFrame, 
    model_name: str = "gemini-2.5-flash-lite",
    api_type: str = "vertex",
    max_tokens_per_part: int = 5_000_000,
    output_dir: str = "outputs",
    base_name: str = "gemini_requests",
    only_valid: bool = True,
    generation_config: Optional[Dict[str, Any]] = None
) -> List[str]:
    """
    Convert DataFrame with prompts to API request files.
    Replaces: format_api_requests.py complexity
    
    Requirements for update:
    - Add only_valid parameter (default True)
    - If only_valid=True and 'is_valid' column exists:
      - Filter to only rows where is_valid=True
    - Log how many rows were filtered out
    - Continue with existing logic for filtered DataFrame
    
    Args:
        df: DataFrame with 'row_id' and 'prompt' columns
        model_name: Model to use for API requests
        api_type: "vertex" for Vertex AI or "direct" for Gemini API (default: vertex)
        max_tokens_per_part: Max tokens per output file
        output_dir: Directory to save files
        base_name: Base name for output files
        only_valid: If True, only submit rows where is_valid=True
        
    Returns:
        List of saved file paths
    """
    # Filter to only valid entries if requested
    processed_df = df.copy()
    
    if only_valid and 'is_valid' in df.columns:
        original_count = len(df)
        processed_df = df[df['is_valid'] == True].copy()
        valid_count = len(processed_df)
        filtered_count = original_count - valid_count
        
        logger.info(f"Validity filter: {original_count} → {valid_count} rows ({filtered_count} invalid rows filtered out)")
        
        if valid_count == 0:
            logger.warning("No valid rows to submit after filtering")
            return []
    elif only_valid and 'is_valid' not in df.columns:
        logger.info("No 'is_valid' column found - submitting all rows")
    elif not only_valid:
        logger.info("only_valid=False - submitting all rows including invalid ones")
    
    # Always filter out rows with null prompts (can't create API requests without prompts)
    if 'prompt' in processed_df.columns:
        before_prompt_filter = len(processed_df)
        processed_df = processed_df[processed_df['prompt'].notna()].copy()
        after_prompt_filter = len(processed_df)
        null_prompts_filtered = before_prompt_filter - after_prompt_filter
        
        if null_prompts_filtered > 0:
            logger.info(f"Filtered out {null_prompts_filtered} rows with null prompts (cannot create API requests)")
        
        if len(processed_df) == 0:
            logger.warning("No rows with valid prompts to submit")
            return []
    
    from .format_api_requests import df_to_api_requests as _df_to_api_requests
    return _df_to_api_requests(processed_df, model_name, api_type, max_tokens_per_part, output_dir, base_name, generation_config)


def results_to_df(jsonl_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load extracted JSONL results into a DataFrame.
    Replaces: Manual JSONL loading and processing
    
    Handles both single-item and list extraction modes:
    - Single extraction: One row per response (backward compatible)
    - List extraction: Multiple rows per response with compound IDs (e.g., chunk_00000001_000)
    
    Args:
        jsonl_path: Path to extracted JSONL results file
        
    Returns:
        DataFrame with results data (may have compound row_ids if list extraction was used)
        
    Example:
        # Single extraction mode
        results_df = results_to_df('outputs/batch_results_123.extracted.jsonl')
        
        # List extraction mode (multiple Q&A pairs per chunk)
        results_df = results_to_df('outputs/multi_qa_results.extracted.jsonl')
        # Will have row_ids like: chunk_00000001_000, chunk_00000001_001, etc.
    """
    jsonl_path = Path(jsonl_path)
    
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Results file not found: {jsonl_path}")
    
    logger.info(f"Loading results from {jsonl_path}")
    
    rows = []
    with open(jsonl_path, 'r') as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows.append(row)
    
    if not rows:
        logger.warning(f"No data found in {jsonl_path}")
        return pd.DataFrame()
    
    df = pd.DataFrame(rows)
    
    # Ensure we have a row_id column
    # Note: Extraction now creates row_id directly (including compound IDs like chunk_00000001_000)
    # But we keep backward compatibility with custom_id and chunk_id
    id_columns = ['row_id', 'custom_id', 'chunk_id']
    id_col = None
    for col in id_columns:
        if col in df.columns:
            id_col = col
            break
    
    if id_col and id_col != 'row_id':
        df['row_id'] = df[id_col]
        # Drop the duplicate column to avoid confusion
        if id_col in ['custom_id', 'chunk_id']:
            df = df.drop(columns=[id_col])
    
    logger.info(f"Loaded {len(df)} results with columns: {list(df.columns)}")
    return df


def merge_results_with_source(source_df: pd.DataFrame, results_df: pd.DataFrame, 
                             has_branching: bool = False) -> pd.DataFrame:
    """
    Merge results DataFrame with source DataFrame from previous round.
    Handles compound IDs for multi-round processing and list extraction.
    
    Key behaviors:
    - has_branching=True: Use parent ID merge (for list extraction that creates new IDs)
    - has_branching=False: Use direct merge (for 1:1 transformations like solving MCQAs)
    - Extracts parent ID by removing the last _NNN suffix (e.g., chunk_00000001_000_002 -> chunk_00000001_000)
    - Preserves all columns from both source and results DataFrames
    - Maintains the original 'text' column throughout all rounds
    
    Branching behavior:
    - has_branching=True → Results have NEW compound IDs, use parent ID merge
    - has_branching=False → Results have SAME IDs as source, use direct merge (default)
    
    Multi-round processing examples:
    - Round 1 (has_branching=True): chunk_00000001 → chunk_00000001_000, chunk_00000001_001
    - Round 2 (has_branching=False): chunk_00000001_000 → chunk_00000001_000 (same ID)
    
    Args:
        source_df: DataFrame from previous round (or original source for Round 1)
        results_df: Results DataFrame from current round (may have compound row_ids)
        has_branching: Whether this round creates new branching IDs (default: False)
        
    Returns:
        Merged DataFrame with all data from both inputs, ready for next round
        
    Example:
        # Round 1: Merge with original source (list extraction creates branching)
        source_df = load_source_data_as_df('data/')
        round1_results = results_to_df('outputs/round1.extracted.jsonl')
        round1_merged = merge_results_with_source(source_df, round1_results, has_branching=True)
        
        # Round 2: Merge with Round 1 data (solving MCQAs, no branching)
        round2_results = results_to_df('outputs/round2.extracted.jsonl')
        round2_merged = merge_results_with_source(round1_merged, round2_results, has_branching=False)
    """
    logger.info(f"Merging source data ({len(source_df)} rows) with results ({len(results_df)} rows)")
    
    results_df = results_df.copy()
    
    if has_branching:
        logger.info(f"🌿 Using parent ID merge (branching mode - list extraction)")
        
        def get_parent_id(row_id):
            """
            Extract parent ID from compound row_id by removing the LAST _NNN suffix.
            
            This connects each result to its immediate parent from the previous round.
            Examples:
                chunk_00000001 -> chunk_00000001 (no compound)
                chunk_00000001_000 -> chunk_00000001 (remove last suffix)
                chunk_00000001_000_002 -> chunk_00000001_000 (remove last suffix)
                chunk_00000001_000_002_005 -> chunk_00000001_000_002 (remove last suffix)
            
            This ensures proper chaining through multiple rounds.
            """
            if isinstance(row_id, str):
                import re
                # Remove only the LAST _NNN suffix
                pattern = r'_\d{3}$'
                parent_id = re.sub(pattern, '', row_id)
                return parent_id if parent_id != row_id else row_id
            return row_id
        
        # Add parent_id column for merging
        results_df['_parent_id'] = results_df['row_id'].apply(get_parent_id)
        
        # Use parent_id merge (source has parent IDs only)
        merged_df = results_df.merge(
            source_df, 
            left_on='_parent_id', 
            right_on='row_id', 
            suffixes=('', '_source'),
            how='left'
        )
        # Keep the original row_id from results
        merged_df = merged_df.drop(columns=['_parent_id', 'row_id_source'])
        # Keep text column from source (will be named text_source after merge)
        if 'text_source' in merged_df.columns:
            merged_df['text'] = merged_df['text_source']
            merged_df = merged_df.drop(columns=['text_source'])
        logger.info(f"Merged using parent IDs")
    else:
        # Direct merge on row_id (no branching - 1:1 transformation)
        logger.info(f"📍 Using direct merge (no branching - 1:1 transformation)")
        merged_df = results_df.merge(source_df, on='row_id', how='left', suffixes=('', '_source'))
        # Text column should already be present from source_df
        logger.info(f"Merged using direct row_id match")
    
    # Report merge statistics
    successful_merges = merged_df[merged_df.columns[0]].notna().sum()
    logger.info(f"Merge complete: {successful_merges} rows with data")
    
    return merged_df


def apply_filters(df: pd.DataFrame, filter_config: Dict[str, Any]) -> pd.DataFrame:
    """
    Apply filters to DataFrame based on configuration.
    Replaces: apply_binary_filter.py + filter_extracted_results.py
    
    Args:
        df: Input DataFrame
        filter_config: Dict with filter criteria
        
    Returns:
        Filtered DataFrame
        
    Example:
        filter_config = {
            'score_threshold': 7,
            'min_length': 100,
            'max_length': 1000,
            'required_fields': ['instruction', 'answer']
        }
        filtered_df = apply_filters(df, filter_config)
    """
    logger.info(f"Applying filters to {len(df)} rows")
    original_count = len(df)
    
    result_df = df.copy()
    
    # Score threshold filter
    if 'score_threshold' in filter_config:
        threshold = filter_config['score_threshold']
        if 'score' in result_df.columns:
            before = len(result_df)
            result_df = result_df[result_df['score'] >= threshold]
            logger.info(f"Score filter (>={threshold}): {before} → {len(result_df)} rows")
    
    # Length filters  
    if 'min_length' in filter_config:
        min_len = filter_config['min_length']
        if 'text' in result_df.columns:
            before = len(result_df)
            result_df = result_df[result_df['text'].str.len() >= min_len]
            logger.info(f"Min length filter (>={min_len}): {before} → {len(result_df)} rows")
    
    if 'max_length' in filter_config:
        max_len = filter_config['max_length']
        if 'text' in result_df.columns:
            before = len(result_df)
            result_df = result_df[result_df['text'].str.len() <= max_len]
            logger.info(f"Max length filter (<={max_len}): {before} → {len(result_df)} rows")
    
    # Required fields filter
    if 'required_fields' in filter_config:
        required_fields = filter_config['required_fields']
        before = len(result_df)
        for field in required_fields:
            if field in result_df.columns:
                result_df = result_df[result_df[field].notna()]
        logger.info(f"Required fields filter: {before} → {len(result_df)} rows")
    
    # Custom query filter
    if 'query' in filter_config:
        query = filter_config['query']
        before = len(result_df)
        result_df = result_df.query(query)
        logger.info(f"Custom query filter '{query}': {before} → {len(result_df)} rows")
    
    logger.info(f"Filtering complete: {original_count} → {len(result_df)} rows ({len(result_df)/original_count*100:.1f}% kept)")
    return result_df


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: List[str],
    exclude_columns: List[str] = None
) -> pd.DataFrame:
    """
    Add 'is_valid' column to DataFrame based on null checking.
    
    Requirements:
    - Check for null/None values in required_columns
    - Skip columns in exclude_columns list
    - Add 'is_valid' column (default True for all rows initially)
    - Set is_valid=False for rows with nulls in required columns
    - Return modified DataFrame with is_valid column
    
    Example:
    df = validate_required_columns(df, ['instruction', 'answer'], exclude_columns=['metadata'])
    """
    # Create a copy to avoid modifying original
    result_df = df.copy()
    
    # Initialize is_valid column with True if it doesn't exist
    if 'is_valid' not in result_df.columns:
        result_df['is_valid'] = True
        logger.info("Created 'is_valid' column with default value True")
    
    # Determine which columns to actually check
    exclude_columns = exclude_columns or []
    columns_to_check = [col for col in required_columns if col not in exclude_columns]
    
    # Check which columns actually exist in DataFrame
    existing_columns = [col for col in columns_to_check if col in result_df.columns]
    missing_columns = [col for col in columns_to_check if col not in result_df.columns]
    
    if missing_columns:
        logger.warning(f"Required columns not found in DataFrame: {missing_columns}")
    
    if not existing_columns:
        logger.info("No columns to validate (either excluded or missing)")
        return result_df
    
    # Mark rows as invalid if they have nulls in required columns
    before_invalid = (~result_df['is_valid']).sum()
    
    for col in existing_columns:
        null_mask = result_df[col].isna()
        invalid_count = null_mask.sum()
        if invalid_count > 0:
            result_df.loc[null_mask, 'is_valid'] = False
            logger.info(f"Column '{col}': {invalid_count} rows marked invalid due to null values")
    
    after_invalid = (~result_df['is_valid']).sum()
    newly_invalid = after_invalid - before_invalid
    
    logger.info(f"Validation complete: {newly_invalid} rows newly marked as invalid")
    logger.info(f"Total valid rows: {result_df['is_valid'].sum()}/{len(result_df)}")
    
    return result_df


def validate_by_score(
    df: pd.DataFrame,
    score_column: str,
    min_score: float,
    max_score: float = None
) -> pd.DataFrame:
    """
    Update 'is_valid' column based on score thresholds.
    
    Requirements:
    - Check if score_column exists in DataFrame
    - If 'is_valid' doesn't exist, create it with all True
    - Set is_valid=False where score < min_score
    - If max_score provided, set is_valid=False where score > max_score
    - Return modified DataFrame
    
    Example:
    df = validate_by_score(df, 'grounding_score', min_score=7.0)
    """
    # Create a copy to avoid modifying original
    result_df = df.copy()
    
    # Check if score column exists
    if score_column not in result_df.columns:
        logger.warning(f"Score column '{score_column}' not found in DataFrame")
        return result_df
    
    # Initialize is_valid column with True if it doesn't exist
    if 'is_valid' not in result_df.columns:
        result_df['is_valid'] = True
        logger.info("Created 'is_valid' column with default value True")
    
    before_invalid = (~result_df['is_valid']).sum()
    
    # Convert score column to numeric, marking non-numeric as NaN
    numeric_scores = pd.to_numeric(result_df[score_column], errors='coerce')
    
    # Mark invalid based on min_score
    below_min_mask = numeric_scores < min_score
    below_min_count = below_min_mask.sum()
    if below_min_count > 0:
        result_df.loc[below_min_mask, 'is_valid'] = False
        logger.info(f"Score < {min_score}: {below_min_count} rows marked invalid")
    
    # Mark invalid based on max_score if provided
    if max_score is not None:
        above_max_mask = numeric_scores > max_score
        above_max_count = above_max_mask.sum()
        if above_max_count > 0:
            result_df.loc[above_max_mask, 'is_valid'] = False
            logger.info(f"Score > {max_score}: {above_max_count} rows marked invalid")
    
    # Mark rows with non-numeric scores as invalid
    non_numeric_mask = numeric_scores.isna() & result_df[score_column].notna()
    non_numeric_count = non_numeric_mask.sum()
    if non_numeric_count > 0:
        result_df.loc[non_numeric_mask, 'is_valid'] = False
        logger.info(f"Non-numeric scores: {non_numeric_count} rows marked invalid")
    
    after_invalid = (~result_df['is_valid']).sum()
    newly_invalid = after_invalid - before_invalid
    
    logger.info(f"Score validation complete: {newly_invalid} rows newly marked as invalid")
    logger.info(f"Total valid rows: {result_df['is_valid'].sum()}/{len(result_df)}")
    
    return result_df


def process_and_submit_batch(
    df: pd.DataFrame,
    extraction_config: str,
    model_name: str = "gemini-2.5-flash-lite",
    api_type: str = "direct",
    max_tokens_per_part: int = 5_000_000,
    output_dir: str = "outputs",
    base_name: str = "batch_processing",
    only_valid: bool = True,
    wait_interval: int = 120
) -> Dict[str, Any]:
    """
    End-to-end: Create batch requests, submit to API, wait for completion, and extract results.
    
    This function combines df_to_api_requests() with the unified batch processor
    to provide a complete pipeline from DataFrame to extracted results.
    
    Args:
        df: DataFrame with data to process
        extraction_config: Path to YAML extraction config file
        model_name: Model to use for API requests
        api_type: API type (direct/vertex)
        max_tokens_per_part: Max tokens per batch file
        output_dir: Directory for all files
        base_name: Base name for batch files
        only_valid: Only submit valid entries
        wait_interval: Seconds between job status checks
        
    Returns:
        Dictionary with processing results and extracted data file paths
    """
    logger.info("🚀 Starting end-to-end batch processing...")
    
    # Step 1: Generate batch request files
    logger.info("📝 Step 1: Generating batch request files...")
    batch_files = df_to_api_requests(
        df, model_name, api_type, max_tokens_per_part, 
        output_dir, base_name, only_valid
    )
    
    if not batch_files:
        logger.warning("No batch files generated - nothing to process")
        return {
            'batch_files': [],
            'processing_results': None,
            'extracted_files': [],
            'status': 'no_data'
        }
    
    logger.info(f"📁 Generated {len(batch_files)} batch files")
    
    # Step 2: Process through unified batch processor
    logger.info("🔄 Step 2: Processing through API...")
    
    from pathlib import Path
    import sys
    import os
    # Add io directory to sys.path for imports
    io_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'io')
    if io_dir not in sys.path:
        sys.path.append(io_dir)
    
    from process_batch import UnifiedBatchProcessor
    
    # Load config to get API type and Vertex AI settings
    from utils.config import load_config
    config = load_config()
    api_type = config.get('api_type', 'vertex')  # Default to Vertex AI
    
    if api_type == "vertex":
        vertex_config = config.get('vertex_config', {})
        processor = UnifiedBatchProcessor(
            wait_interval=wait_interval, 
            model_name=model_name,
            api_type=api_type,
            project_id=vertex_config.get('project_id'),
            location=vertex_config.get('location', 'us-central1'),
            bucket_name=vertex_config.get('bucket_name')
        )
    else:
        processor = UnifiedBatchProcessor(
            wait_interval=wait_interval, 
            model_name=model_name,
            api_type=api_type
        )
    
    # Single batch is just a trivial case of multi-batch processing
    logger.info(f"Processing {len(batch_files)} batch file(s)...")
    
    # Always use the general batch_files method (single batch is just multi-batch with 1 file)
    processing_results = processor.process_batch_files(
        batch_files, extraction_config, output_dir, start_from=0
    )
    
    # Step 3: Collect extracted files
    extracted_files = []
    if processing_results['processed_results']:
        for result in processing_results['processed_results']:
            result_files = result.get('result_files', {})
            extracted_file = result_files.get('extracted_file')
            if extracted_file:
                extracted_files.append(extracted_file)
    
    # Add combined file if exists
    if processing_results['combined_results_file']:
        extracted_files.append(processing_results['combined_results_file'])
    
    logger.info(f"✅ End-to-end processing complete!")
    logger.info(f"📊 Success rate: {processing_results['success_rate']:.1f}%")
    logger.info(f"📁 Extracted files: {len(extracted_files)}")
    
    return {
        'batch_files': batch_files,
        'processing_results': processing_results,
        'extracted_files': extracted_files,
        'status': 'completed' if processing_results['failed_files'] == 0 else 'partial_success'
    }