#!/usr/bin/env python3
"""
Dataset formatter toolkit for converting JSONL to parquet with flexible formatting.

This module provides building blocks that can be easily combined to create
any dataset format. Future Claude Code instances can use these utilities
to implement new formats without modifying this core file.
"""

import json
import argparse
import glob
import os
import sys
import importlib.util
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import pandas as pd
import logging
import copy

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# CORE UTILITIES - Building blocks for format conversion
# ============================================================================

def load_jsonl_file(file_path: str) -> List[Dict]:
    """
    Load entries from a JSONL file.
    
    Args:
        file_path: Path to JSONL file
        
    Returns:
        List of dictionaries
    """
    entries = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning(f"Error parsing line {line_num} in {file_path}: {e}")
    return entries


def load_template_module(template_path: str) -> Any:
    """
    Dynamically load a Python template module.
    
    Args:
        template_path: Path to the template .py file
        
    Returns:
        Loaded module object
    """
    spec = importlib.util.spec_from_file_location("template", template_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def substitute_variables(template: Any, data: Dict[str, Any], 
                         strict: bool = False) -> Any:
    """
    Recursively substitute {variable} placeholders in a template.
    
    Args:
        template: Can be dict, list, string, or any nested combination
        data: Dictionary of variable values
        strict: If True, raise error for missing variables; if False, leave unchanged
        
    Returns:
        Template with variables substituted
    """
    if isinstance(template, dict):
        return {k: substitute_variables(v, data, strict) for k, v in template.items()}
    elif isinstance(template, list):
        return [substitute_variables(item, data, strict) for item in template]
    elif isinstance(template, str):
        # Handle single variable placeholder
        if template.startswith('{') and template.endswith('}') and template.count('{') == 1:
            var_name = template[1:-1]
            if var_name in data:
                return data[var_name]
            elif strict:
                raise KeyError(f"Variable '{var_name}' not found in data")
            else:
                return None  # Or could return template unchanged
        
        # Handle multiple variables in a string
        result = template
        for key, value in data.items():
            placeholder = f"{{{key}}}"
            if placeholder in result:
                result = result.replace(placeholder, str(value) if value is not None else '')
        return result
    else:
        return template


def handle_nullable_fields(data: Any, nullable_rules: Dict[str, Any] = None) -> Any:
    """
    Process data to handle null/empty values according to rules.
    
    Args:
        data: Data structure to process
        nullable_rules: Dictionary defining how to handle null values
                       e.g., {"field_name": "set_to_null_if_empty"}
    
    Returns:
        Processed data
    """
    if not nullable_rules:
        return data
        
    if isinstance(data, dict):
        result = {}
        for key, value in data.items():
            if key in nullable_rules:
                rule = nullable_rules[key]
                if rule == "set_to_null_if_empty":
                    if value == '' or value == 'null' or value is None:
                        result[key] = None
                    else:
                        result[key] = value
                else:
                    result[key] = value
            else:
                result[key] = handle_nullable_fields(value, nullable_rules)
        return result
    elif isinstance(data, list):
        return [handle_nullable_fields(item, nullable_rules) for item in data]
    else:
        return data


def convert_entries_to_parquet(entries: List[Dict], output_path: str,
                              columns_to_keep: Optional[List[str]] = None) -> None:
    """
    Convert list of entries to parquet file.
    
    Args:
        entries: List of dictionaries to convert
        output_path: Path for output parquet file
        columns_to_keep: If specified, only keep these columns
    """
    df = pd.DataFrame(entries)
    
    if columns_to_keep:
        df = df[columns_to_keep]
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    df.to_parquet(output_path, index=False, engine='pyarrow')
    logger.info(f"Saved {len(df)} entries to {output_path}")


def apply_transformation(entries: List[Dict], 
                        transform_func: callable,
                        **kwargs) -> List[Dict]:
    """
    Apply a transformation function to each entry.
    
    Args:
        entries: List of entries to transform
        transform_func: Function that takes an entry dict and returns transformed dict
        **kwargs: Additional arguments to pass to transform_func
        
    Returns:
        List of transformed entries
    """
    transformed = []
    for entry in entries:
        try:
            result = transform_func(entry, **kwargs)
            if result is not None:
                transformed.append(result)
        except Exception as e:
            logger.warning(f"Error transforming entry: {e}")
    return transformed


def combine_jsonl_files(file_pattern: str) -> List[Dict]:
    """
    Load and combine multiple JSONL files matching a pattern.
    
    Args:
        file_pattern: Glob pattern for files
        
    Returns:
        Combined list of entries from all files
    """
    files = sorted(glob.glob(file_pattern))
    all_entries = []
    
    for file_path in files:
        logger.info(f"Loading {file_path}")
        entries = load_jsonl_file(file_path)
        all_entries.extend(entries)
        
    logger.info(f"Loaded {len(all_entries)} total entries from {len(files)} files")
    return all_entries


# ============================================================================
# TEMPLATE-BASED CONVERSION - Higher-level utility for template-based formats
# ============================================================================

def convert_with_template(entries: List[Dict], 
                         template_path: str,
                         **override_vars) -> List[Dict]:
    """
    Convert entries using a Python template file.
    
    The template file should define:
    - messages_template: The structure to create for each entry
    - nullable_fields (optional): List of fields that can be None
    - default_values (optional): Default values for missing fields
    
    Args:
        entries: List of input entries
        template_path: Path to template .py file
        **override_vars: Variables to override/add (e.g., system_prompt="...")
        
    Returns:
        List of converted entries
    """
    # Load the template
    template_module = load_template_module(template_path)
    
    # Check which template type is available
    has_messages_template = hasattr(template_module, 'messages_template')
    has_output_template = hasattr(template_module, 'output_template')
    
    if not has_messages_template and not has_output_template:
        raise ValueError("Template must define either 'messages_template' or 'output_template'")
    
    nullable_fields = getattr(template_module, 'nullable_fields', [])
    default_values = getattr(template_module, 'default_values', {})
    
    converted_entries = []
    
    for entry in entries:
        # Prepare variables
        variables = {**default_values, **entry, **override_vars}
        
        if has_messages_template:
            # Chat-style format (single messages column)
            messages_template = template_module.messages_template
            messages = substitute_variables(copy.deepcopy(messages_template), variables)
            
            # Handle nullable fields
            if nullable_fields:
                nullable_rules = {field: "set_to_null_if_empty" for field in nullable_fields}
                messages = handle_nullable_fields(messages, nullable_rules)
            
            # Create the final entry with messages column
            converted = {"messages": messages}
        else:
            # Multi-column format (output_template)
            output_template = template_module.output_template
            output = substitute_variables(copy.deepcopy(output_template), variables)
            
            # Handle nullable fields
            if nullable_fields:
                nullable_rules = {field: "set_to_null_if_empty" for field in nullable_fields}
                output = handle_nullable_fields(output, nullable_rules)
            
            # Use the output directly as the converted entry
            converted = output
        
        # Preserve metadata fields (those starting with _)
        for key, value in entry.items():
            if key.startswith('_'):
                converted[key] = value
                
        converted_entries.append(converted)
    
    return converted_entries


# ============================================================================
# EXAMPLE IMPLEMENTATIONS - Can be moved to separate files
# ============================================================================

def standard_format_transform(entry: Dict) -> Dict:
    """Example: Transform to standard OpenAI format."""
    return {
        "messages": [
            {"role": "user", "content": entry.get("instruction", "")},
            {"role": "assistant", "content": entry.get("grounded_answer", "")}
        ]
    }


# ============================================================================
# MAIN CLI - Simple interface for common operations
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Dataset formatter toolkit - convert JSONL to parquet with flexible formatting'
    )
    parser.add_argument(
        '--input-pattern',
        required=True,
        help='Glob pattern for input JSONL files'
    )
    parser.add_argument(
        '--output',
        required=True,
        help='Output parquet file path'
    )
    parser.add_argument(
        '--template',
        help='Path to format template .py file (optional)'
    )
    parser.add_argument(
        '--combine',
        action='store_true',
        help='Combine multiple input files into one output'
    )
    parser.add_argument(
        '--system-prompt',
        help='System prompt for templates that use it'
    )
    
    args = parser.parse_args()
    
    # Load entries
    if args.combine:
        entries = combine_jsonl_files(args.input_pattern)
    else:
        # Process first file only
        files = sorted(glob.glob(args.input_pattern))
        if not files:
            logger.error(f"No files found matching {args.input_pattern}")
            return
        entries = load_jsonl_file(files[0])
    
    # Apply template if provided
    if args.template:
        if not os.path.exists(args.template):
            logger.error(f"Template file not found: {args.template}")
            return
            
        # Convert using template
        override_vars = {}
        if args.system_prompt:
            override_vars['system_prompt'] = args.system_prompt
            
        entries = convert_with_template(entries, args.template, **override_vars)
    else:
        # Default: use standard format
        entries = apply_transformation(entries, standard_format_transform)
    
    # Save to parquet
    convert_entries_to_parquet(entries, args.output)
    

if __name__ == "__main__":
    main()