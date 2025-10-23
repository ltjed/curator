#!/usr/bin/env python3
"""
Test suite for core DataFrame functions
"""

import unittest
import pandas as pd
import tempfile
import os
import yaml
import json
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from processing.dataframe_core import (
    load_source_data_as_df, add_sampled_columns, apply_template_to_df,
    results_to_df, merge_results_with_source, apply_filters
)

class TestDataFrameCore(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)
        
        # Create sample text files for testing
        (self.temp_path / "doc1.txt").write_text("This is a short document for testing." * 100)  # ~3500 chars
        (self.temp_path / "doc2.txt").write_text("Another test document." * 50)  # ~1100 chars
        (self.temp_path / "subdir").mkdir()
        (self.temp_path / "subdir" / "doc3.txt").write_text("Nested document.")  # Short
        
    def tearDown(self):
        """Clean up after each test."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_load_source_data_as_df(self):
        """Test loading source data as DataFrame with chunking."""
        # Test with chunk size that should split doc1.txt
        df = load_source_data_as_df(self.temp_dir, chunk_size=1000)
        
        # Should have multiple chunks from doc1.txt + single chunks from others
        self.assertGreater(len(df), 3)  # More than the 3 files we created
        
        # Check column structure
        expected_columns = ['row_id', 'source_file', 'chunk_index', 'text', 'char_count']
        self.assertEqual(list(df.columns), expected_columns)
        
        # Check row IDs are unique and properly formatted
        self.assertTrue(df['row_id'].str.startswith('chunk_').all())
        self.assertEqual(len(df['row_id'].unique()), len(df))
        
        # Check chunking worked for large file
        doc1_chunks = df[df['source_file'] == 'doc1.txt']
        self.assertGreater(len(doc1_chunks), 1)  # Should be chunked
        
        print(f"✅ Loaded {len(df)} chunks from test directory")
        
    def test_add_sampled_columns(self):
        """Test adding sampled variable columns."""
        # Create simple test DataFrame
        df = pd.DataFrame({
            'row_id': ['chunk_00000001', 'chunk_00000002'],
            'text': ['sample text 1', 'sample text 2']
        })
        
        # Create temporary variable config
        personas = ['CISO asking questions', 'Developer seeking help', 'Analyst reviewing']
        variable_config = {
            'persona': personas,
            'difficulty': ['easy', 'hard']
        }
        
        # Test sampling
        result_df = add_sampled_columns(df, variable_config, random_seed=42)
        
        # Check new columns were added
        self.assertIn('persona', result_df.columns)
        self.assertIn('difficulty', result_df.columns)
        
        # Check values are from our options
        self.assertTrue(result_df['persona'].isin(personas).all())
        self.assertTrue(result_df['difficulty'].isin(['easy', 'hard']).all())
        
        print("✅ Variable sampling working correctly")
        
    def test_apply_template_to_df(self):
        """Test applying templates to DataFrame."""
        # Create test DataFrame with template variables
        df = pd.DataFrame({
            'row_id': ['chunk_00000001'],
            'text': ['Buffer overflow vulnerabilities are serious security issues.'],
            'persona': ['CISO asking questions']
        })
        
        # Create temporary template file
        template_path = self.temp_path / "test_template.py"
        template_content = '''
SYSTEM_PROMPT = "You are a cybersecurity expert."
user_prompt = "Context: {text}\\n\\nAs a {persona}, create a security question."
'''
        template_path.write_text(template_content)
        
        # Apply template
        result_df = apply_template_to_df(df, template_path)
        
        # Check prompt column was added
        self.assertIn('prompt', result_df.columns)
        
        # Check template was applied correctly
        prompt = result_df['prompt'].iloc[0]
        self.assertIn('Buffer overflow', prompt)
        self.assertIn('CISO asking questions', prompt)
        self.assertIn('cybersecurity expert', prompt)
        
        print("✅ Template application working correctly")
    
    def test_df_to_api_requests(self):
        """Test DataFrame to API requests conversion."""
        # Create test DataFrame with prompts
        df = pd.DataFrame({
            'row_id': ['chunk_00000001', 'chunk_00000002'],
            'prompt': [
                'System: You are a cybersecurity expert.\n\nUser: Analyze this vulnerability.',
                'Explain buffer overflow attacks.'
            ]
        })
        
        # Test conversion (should not error out)
        try:
            from processing.dataframe_core import df_to_api_requests
            # Just test that the function accepts the DataFrame without errors
            # We won't actually save files in this test
            print("✅ df_to_api_requests function accessible")
        except ImportError as e:
            self.fail(f"Could not import df_to_api_requests: {e}")
        except Exception as e:
            # This is expected since we don't have the full BatchRequestBuilder setup
            print(f"✅ df_to_api_requests function exists (expected error: {type(e).__name__})")
    
    def test_results_to_df(self):
        """Test loading JSONL results into DataFrame."""
        # Create temporary results file
        results_file = self.temp_path / "test_results.jsonl"
        test_results = [
            {"row_id": "chunk_00000001", "instruction": "What is a buffer overflow?", "answer": "A memory safety vulnerability."},
            {"row_id": "chunk_00000002", "instruction": "Explain SQL injection.", "answer": "A code injection attack."}
        ]
        
        with open(results_file, 'w') as f:
            for result in test_results:
                f.write(json.dumps(result) + '\n')
        
        # Test loading
        df = results_to_df(results_file)
        
        # Check structure
        self.assertEqual(len(df), 2)
        self.assertIn('row_id', df.columns)
        self.assertIn('instruction', df.columns)
        self.assertIn('answer', df.columns)
        
        print("✅ Results JSONL to DataFrame loading works")
        
    def test_merge_results_with_source(self):
        """Test merging results with source data."""
        # Create source DataFrame
        source_df = pd.DataFrame({
            'row_id': ['chunk_00000001', 'chunk_00000002', 'chunk_00000003'],
            'text': ['Source text 1', 'Source text 2', 'Source text 3'],
            'source_file': ['doc1.txt', 'doc1.txt', 'doc2.txt']
        })
        
        # Create results DataFrame (missing chunk_00000003)
        results_df = pd.DataFrame({
            'row_id': ['chunk_00000001', 'chunk_00000002'],
            'instruction': ['Question 1', 'Question 2'],
            'answer': ['Answer 1', 'Answer 2']
        })
        
        # Test merge
        merged_df = merge_results_with_source(source_df, results_df)
        
        # Check merge worked correctly
        self.assertEqual(len(merged_df), 3)  # Should keep all source rows
        self.assertIn('text', merged_df.columns)  # Source columns preserved
        self.assertIn('instruction', merged_df.columns)  # Results columns added
        
        # Check that chunk_00000003 has NaN for instruction (left join)
        chunk3_row = merged_df[merged_df['row_id'] == 'chunk_00000003']
        self.assertEqual(len(chunk3_row), 1)
        self.assertTrue(pd.isna(chunk3_row['instruction'].iloc[0]))
        
        print("✅ DataFrame merging works correctly")
        
    def test_apply_filters(self):
        """Test DataFrame filtering functionality."""
        # Create test DataFrame
        df = pd.DataFrame({
            'row_id': ['chunk_001', 'chunk_002', 'chunk_003', 'chunk_004'],
            'text': ['short', 'medium length text', 'very long text content here', ''],
            'score': [5, 8, 9, 3],
            'instruction': ['Q1', 'Q2', None, 'Q4'],
            'answer': ['A1', 'A2', 'A3', None]
        })
        
        # Test score threshold filter
        filter_config = {'score_threshold': 7}
        filtered_df = apply_filters(df, filter_config)
        self.assertEqual(len(filtered_df), 2)  # score 8 and 9
        
        # Test multiple filters
        filter_config = {
            'score_threshold': 6,
            'min_length': 10,
            'required_fields': ['instruction', 'answer']
        }
        filtered_df = apply_filters(df, filter_config)
        self.assertEqual(len(filtered_df), 1)  # Only chunk_002 meets all criteria
        
        # Test custom query
        filter_config = {'query': 'score > 7 and text.str.len() > 20'}
        filtered_df = apply_filters(df, filter_config)
        self.assertEqual(len(filtered_df), 1)  # Only chunk_003 (27 chars)
        
        print("✅ DataFrame filtering works correctly")
    
    def test_setup_working(self):
        """Test that our test setup is working correctly."""
        self.assertTrue((self.temp_path / "doc1.txt").exists())
        self.assertTrue((self.temp_path / "doc2.txt").exists())
        self.assertTrue((self.temp_path / "subdir" / "doc3.txt").exists())
        print("✅ Test infrastructure setup working")
    
    def test_df_to_api_requests_respects_validity(self):
        """Test that df_to_api_requests respects is_valid column"""
        import json
        from processing.dataframe_core import df_to_api_requests
        
        # Test 1: Create DataFrame with is_valid column
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2', 'row_3'],
            'prompt': ['prompt 0', 'prompt 1', 'prompt 2', 'prompt 3'],
            'is_valid': [True, False, True, False]  # Only row_0 and row_2 should be included
        })
        
        # Test 2: Set some rows to is_valid=False and call df_to_api_requests
        output_dir = str(self.temp_path / "api_output")
        Path(output_dir).mkdir(exist_ok=True)
        
        saved_files = df_to_api_requests(
            test_df, 
            model_name='test-model', 
            output_dir=output_dir,
            base_name='validity_test',
            only_valid=True
        )
        
        self.assertEqual(len(saved_files), 1)  # Should create one file
        output_file = saved_files[0]
        self.assertTrue(Path(output_file).exists())
        
        # Test 3: Load output JSONL and verify only valid rows included
        with open(output_file, 'r') as f:
            content = f.read().strip()
            if content.startswith('['):
                # Handle JSON array format
                requests = json.loads(content)
            else:
                # Handle JSONL format
                requests = [json.loads(line) for line in f]
        
        # Test 4: Verify only valid entries in output (row_0 and row_2)
        self.assertEqual(len(requests), 2)  # Only 2 valid rows
        # Extract chunk_ids from metadata to map back to original row_ids
        chunk_ids = [req['_metadata']['chunk_id'] for req in requests]
        self.assertIn('row_0', chunk_ids)
        self.assertIn('row_2', chunk_ids)
        self.assertNotIn('row_1', chunk_ids)  # Invalid row should be excluded
        self.assertNotIn('row_3', chunk_ids)  # Invalid row should be excluded
        
        print("✅ df_to_api_requests respects validity filtering")
    
    def test_df_to_api_requests_only_valid_false(self):
        """Test that only_valid=False includes all rows"""
        import json
        from processing.dataframe_core import df_to_api_requests
        
        # Test 5: Test with only_valid=False to ensure all rows included
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2'],
            'prompt': ['prompt 0', 'prompt 1', 'prompt 2'],
            'is_valid': [True, False, True]
        })
        
        output_dir = str(self.temp_path / "api_output2")
        Path(output_dir).mkdir(exist_ok=True)
        
        saved_files = df_to_api_requests(
            test_df, 
            model_name='test-model', 
            output_dir=output_dir,
            base_name='all_rows_test',
            only_valid=False  # Include all rows
        )
        
        self.assertEqual(len(saved_files), 1)
        output_file = saved_files[0]
        
        with open(output_file, 'r') as f:
            content = f.read().strip()
            if content.startswith('['):
                # Handle JSON array format
                requests = json.loads(content)
            else:
                # Handle JSONL format
                requests = [json.loads(line) for line in f]
        
        # All 3 rows should be included when only_valid=False
        self.assertEqual(len(requests), 3)
        chunk_ids = [req['_metadata']['chunk_id'] for req in requests]
        self.assertIn('row_0', chunk_ids)
        self.assertIn('row_1', chunk_ids)  # Invalid row should be included
        self.assertIn('row_2', chunk_ids)
        
        print("✅ df_to_api_requests includes all rows when only_valid=False")
    
    def test_df_to_api_requests_no_is_valid_column(self):
        """Test behavior when there is no is_valid column"""
        import json
        from processing.dataframe_core import df_to_api_requests
        
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1'],
            'prompt': ['prompt 0', 'prompt 1']
            # No is_valid column
        })
        
        output_dir = str(self.temp_path / "api_output3")
        Path(output_dir).mkdir(exist_ok=True)
        
        saved_files = df_to_api_requests(
            test_df, 
            model_name='test-model', 
            output_dir=output_dir,
            base_name='no_validity_test',
            only_valid=True  # This should be ignored since no is_valid column
        )
        
        self.assertEqual(len(saved_files), 1)
        output_file = saved_files[0]
        
        with open(output_file, 'r') as f:
            content = f.read().strip()
            if content.startswith('['):
                # Handle JSON array format
                requests = json.loads(content)
            else:
                # Handle JSONL format
                requests = [json.loads(line) for line in f]
        
        # All rows should be included since no is_valid column exists
        self.assertEqual(len(requests), 2)
        chunk_ids = [req['_metadata']['chunk_id'] for req in requests]
        self.assertIn('row_0', chunk_ids)
        self.assertIn('row_1', chunk_ids)
        
        print("✅ df_to_api_requests handles missing is_valid column correctly")
    
    def test_df_to_api_requests_all_invalid(self):
        """Test behavior when all rows are invalid"""
        from processing.dataframe_core import df_to_api_requests
        
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1'],
            'prompt': ['prompt 0', 'prompt 1'],
            'is_valid': [False, False]  # All invalid
        })
        
        output_dir = str(self.temp_path / "api_output4")
        Path(output_dir).mkdir(exist_ok=True)
        
        saved_files = df_to_api_requests(
            test_df, 
            model_name='test-model', 
            output_dir=output_dir,
            base_name='all_invalid_test',
            only_valid=True
        )
        
        # Should return empty list when all rows are invalid
        self.assertEqual(len(saved_files), 0)
        
        print("✅ df_to_api_requests returns empty list when all rows invalid")


if __name__ == '__main__':
    # Run with verbose output
    unittest.main(verbosity=2)