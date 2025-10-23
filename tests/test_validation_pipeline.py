"""
Integration test for the complete validation pipeline
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import json
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from processing.dataframe_core import (
    load_source_data_as_df, 
    validate_required_columns, 
    validate_by_score,
    df_to_api_requests
)


def test_complete_validation_pipeline():
    """
    End-to-end test of validation pipeline:
    1. Load test data with load_source_data_as_df()
    2. Add some null values to specific rows
    3. Add a score column with various values
    4. Run validate_required_columns()
    5. Run validate_by_score()
    6. Verify is_valid column has correct values
    7. Run df_to_api_requests()
    8. Verify only valid entries in output
    """
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        # Step 1: Create test data files
        test_data_dir = temp_path / "test_data"
        test_data_dir.mkdir()
        
        # Create some test files
        (test_data_dir / "doc1.txt").write_text("This is document 1 with some content")
        (test_data_dir / "doc2.txt").write_text("This is document 2 with different content")
        (test_data_dir / "doc3.txt").write_text("This is document 3 with more content")
        
        print("📁 Created test data files")
        
        # Step 2: Load test data with load_source_data_as_df()
        df = load_source_data_as_df(str(test_data_dir), chunk_size=100)
        
        assert len(df) > 0, "Should have loaded some data"
        assert 'row_id' in df.columns
        assert 'text' in df.columns
        print(f"✅ Loaded {len(df)} chunks from test data")
        
        # Step 3: Add some null values to specific rows and add prompts
        df['prompt'] = df['text'] + " - converted to prompt"
        df.loc[1, 'prompt'] = None  # Make row 1 have null prompt
        df.loc[2, 'text'] = None    # Make row 2 have null text
        
        # Step 4: Add a score column with various values
        df['score'] = [8.5, 6.0, 9.0] + [7.5] * (len(df) - 3)  # Ensure we have enough scores
        df.loc[0, 'score'] = 8.5  # Valid score
        if len(df) > 1:
            df.loc[1, 'score'] = 6.0  # Invalid score (< 7.0)
        if len(df) > 2:
            df.loc[2, 'score'] = 'invalid_score'  # Non-numeric score
            
        print(f"📝 Added prompt and score columns, introduced nulls and invalid scores")
        print(f"DataFrame shape before validation: {df.shape}")
        
        # Step 5: Run validate_required_columns()
        df = validate_required_columns(df, ['prompt', 'text'])
        
        # Step 6: Run validate_by_score()
        df = validate_by_score(df, 'score', min_score=7.0)
        
        print(f"🔍 After validation:")
        print(f"  Valid rows: {df['is_valid'].sum()}")
        print(f"  Invalid rows: {(~df['is_valid']).sum()}")
        
        # Step 7: Verify is_valid column has correct values
        assert 'is_valid' in df.columns, "is_valid column should exist"
        
        # Row 0 should be valid (no nulls, score >= 7.0)
        assert df.loc[0, 'is_valid'] == True, "Row 0 should be valid"
        
        # Row 1 should be invalid (null prompt AND score < 7.0)
        if len(df) > 1:
            assert df.loc[1, 'is_valid'] == False, "Row 1 should be invalid (null prompt, low score)"
        
        # Row 2 should be invalid (null text AND non-numeric score)
        if len(df) > 2:
            assert df.loc[2, 'is_valid'] == False, "Row 2 should be invalid (null text, non-numeric score)"
        
        print("✅ Validation logic working correctly")
        
        # Step 8: Run df_to_api_requests() 
        output_dir = temp_path / "api_output"
        output_dir.mkdir()
        
        saved_files = df_to_api_requests(
            df,
            model_name='test-model',
            output_dir=str(output_dir),
            base_name='integration_test',
            only_valid=True
        )
        
        # Step 9: Verify only valid entries in output
        assert len(saved_files) > 0, "Should have created at least one output file"
        
        output_file = saved_files[0]
        assert Path(output_file).exists(), "Output file should exist"
        
        # Load and check contents
        with open(output_file, 'r') as f:
            content = f.read().strip()
            if content.startswith('['):
                # Handle JSON array format
                requests = json.loads(content)
            else:
                # Handle JSONL format  
                requests = [json.loads(line) for line in f]
        
        # Should only have valid entries
        valid_count = df['is_valid'].sum()
        assert len(requests) == valid_count, f"Should have {valid_count} valid requests, got {len(requests)}"
        
        # All requests should correspond to valid rows
        chunk_ids_in_output = [req['_metadata']['chunk_id'] for req in requests]
        valid_row_ids = df[df['is_valid']]['row_id'].tolist()
        
        for chunk_id in chunk_ids_in_output:
            assert chunk_id in valid_row_ids, f"Request chunk_id {chunk_id} should be from a valid row"
        
        print(f"✅ Only valid entries ({len(requests)}) were submitted to API")
        print("🎉 Complete validation pipeline integration test passed!")


def test_validation_pipeline_all_valid():
    """Test pipeline when all entries are valid"""
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        test_data_dir = temp_path / "test_data"
        test_data_dir.mkdir()
        
        # Create test files with good data
        (test_data_dir / "doc1.txt").write_text("Valid document 1")
        (test_data_dir / "doc2.txt").write_text("Valid document 2")
        
        # Load and process
        df = load_source_data_as_df(str(test_data_dir), chunk_size=50)
        df['prompt'] = df['text'] + " - prompt"
        df['score'] = 8.5  # All good scores
        
        # Validate
        df = validate_required_columns(df, ['prompt', 'text'])
        df = validate_by_score(df, 'score', min_score=7.0)
        
        # All should be valid
        assert df['is_valid'].all(), "All entries should be valid"
        
        # API submission should include all
        output_dir = temp_path / "api_output"
        output_dir.mkdir()
        
        saved_files = df_to_api_requests(
            df,
            output_dir=str(output_dir),
            base_name='all_valid_test'
        )
        
        assert len(saved_files) > 0
        
        with open(saved_files[0], 'r') as f:
            content = f.read().strip()
            requests = json.loads(content) if content.startswith('[') else [json.loads(line) for line in f]
        
        assert len(requests) == len(df), "All valid rows should be in output"
        print("✅ All-valid pipeline test passed!")


def test_validation_pipeline_all_invalid():
    """Test pipeline when all entries are invalid"""
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        test_data_dir = temp_path / "test_data"
        test_data_dir.mkdir()
        
        # Create test file
        (test_data_dir / "doc1.txt").write_text("Test document")
        
        # Load and make all invalid
        df = load_source_data_as_df(str(test_data_dir), chunk_size=50)
        df['prompt'] = None  # All prompts null
        df['score'] = 5.0    # All scores too low
        
        # Validate
        df = validate_required_columns(df, ['prompt'])
        df = validate_by_score(df, 'score', min_score=7.0)
        
        # All should be invalid
        assert not df['is_valid'].any(), "All entries should be invalid"
        
        # API submission should be empty
        output_dir = temp_path / "api_output"
        output_dir.mkdir()
        
        saved_files = df_to_api_requests(
            df,
            output_dir=str(output_dir),
            base_name='all_invalid_test'
        )
        
        # Should return empty list when no valid rows
        assert len(saved_files) == 0, "Should not create files when all invalid"
        print("✅ All-invalid pipeline test passed!")


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])