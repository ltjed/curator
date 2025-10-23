#!/usr/bin/env python3
"""
Test suite for the Data Sampler utility.

Tests cover:
- File discovery and reading
- Different sampling strategies
- Compressed and uncompressed files
- Edge cases and error handling
- Display formatting
"""

import json
import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_sampler import DataSampler, SamplingStrategy


class TestDataSampler(unittest.TestCase):
    """Test cases for the DataSampler class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)
        
        # Create sample data
        self.sample_data = [
            {"id": "entry1", "text": "First entry", "value": 100},
            {"id": "entry2", "text": "Second entry", "value": 200},
            {"id": "entry3", "text": "Third entry", "value": 300},
            {"id": "entry4", "text": "Fourth entry", "value": 400},
            {"id": "entry5", "text": "Fifth entry", "value": 500},
        ]
        
        # Create uncompressed JSONL file
        self.jsonl_file = self.temp_path / "data.jsonl"
        with open(self.jsonl_file, 'w') as f:
            for entry in self.sample_data:
                json.dump(entry, f)
                f.write('\n')
        
        # Create compressed JSONL file
        self.jsonl_gz_file = self.temp_path / "data.jsonl.gz"
        with gzip.open(self.jsonl_gz_file, 'wt') as f:
            for entry in self.sample_data:
                json.dump(entry, f)
                f.write('\n')
        
        # Create nested directory structure
        nested_dir = self.temp_path / "nested" / "data"
        nested_dir.mkdir(parents=True)
        self.nested_file = nested_dir / "nested.jsonl"
        with open(self.nested_file, 'w') as f:
            json.dump({"id": "nested1", "text": "Nested entry"}, f)
            f.write('\n')
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test DataSampler initialization."""
        # Valid path
        sampler = DataSampler(self.temp_path)
        self.assertEqual(sampler.data_path, self.temp_path)
        
        # Non-existent path
        with self.assertRaises(FileNotFoundError):
            DataSampler("/nonexistent/path")
    
    def test_find_data_files(self):
        """Test finding data files in directory."""
        sampler = DataSampler(self.temp_path)
        files = sampler._find_data_files()
        
        # Should find both compressed and uncompressed files
        file_names = [f.name for f in files]
        self.assertIn("data.jsonl", file_names)
        self.assertIn("data.jsonl.gz", file_names)
        self.assertIn("nested.jsonl", file_names)
        
        # Test with single file
        sampler_file = DataSampler(self.jsonl_file)
        files = sampler_file._find_data_files()
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0], self.jsonl_file)
    
    def test_read_jsonl_file(self):
        """Test reading JSONL files."""
        sampler = DataSampler(self.temp_path)
        
        # Test uncompressed file
        entries = list(sampler._read_jsonl_file(self.jsonl_file))
        self.assertEqual(len(entries), 5)
        self.assertEqual(entries[0]["id"], "entry1")
        
        # Test compressed file
        entries_gz = list(sampler._read_jsonl_file(self.jsonl_gz_file))
        self.assertEqual(len(entries_gz), 5)
        self.assertEqual(entries_gz[0]["id"], "entry1")
        
        # Test malformed JSONL
        bad_file = self.temp_path / "bad.jsonl"
        with open(bad_file, 'w') as f:
            f.write('{"valid": "entry"}\n')
            f.write('invalid json\n')
            f.write('{"another": "valid"}\n')
        
        sampler_verbose = DataSampler(self.temp_path, verbose=True)
        entries = list(sampler_verbose._read_jsonl_file(bad_file))
        self.assertEqual(len(entries), 2)  # Should skip invalid line
    
    def test_count_entries(self):
        """Test counting entries in files."""
        sampler = DataSampler(self.temp_path)
        
        count = sampler._count_entries(self.jsonl_file)
        self.assertEqual(count, 5)
        
        count_gz = sampler._count_entries(self.jsonl_gz_file)
        self.assertEqual(count_gz, 5)
    
    def test_sampling_strategies(self):
        """Test different sampling strategies."""
        sampler = DataSampler(self.jsonl_file)
        
        # Random sampling
        random_samples = sampler.sample(n=3, strategy=SamplingStrategy.RANDOM, seed=42)
        self.assertEqual(len(random_samples), 3)
        # Check reproducibility with seed
        random_samples2 = sampler.sample(n=3, strategy=SamplingStrategy.RANDOM, seed=42)
        self.assertEqual(random_samples, random_samples2)
        
        # Sequential sampling
        seq_samples = sampler.sample(n=3, strategy=SamplingStrategy.SEQUENTIAL)
        self.assertEqual(len(seq_samples), 3)
        self.assertEqual(seq_samples[0]["id"], "entry1")
        self.assertEqual(seq_samples[1]["id"], "entry2")
        
        # First sampling
        first_samples = sampler.sample(n=2, strategy=SamplingStrategy.FIRST)
        self.assertEqual(len(first_samples), 2)
        self.assertEqual(first_samples[0]["id"], "entry1")
        
        # Last sampling
        last_samples = sampler.sample(n=2, strategy=SamplingStrategy.LAST)
        self.assertEqual(len(last_samples), 2)
        self.assertEqual(last_samples[-1]["id"], "entry5")
    
    def test_sample_more_than_available(self):
        """Test sampling when requesting more entries than available."""
        sampler = DataSampler(self.jsonl_file)
        
        # Should return all available entries
        samples = sampler.sample(n=10, strategy=SamplingStrategy.RANDOM)
        self.assertEqual(len(samples), 5)
    
    def test_empty_directory(self):
        """Test handling of empty directory."""
        empty_dir = self.temp_path / "empty"
        empty_dir.mkdir()
        
        sampler = DataSampler(empty_dir)
        with self.assertRaises(ValueError) as ctx:
            sampler.sample()
        self.assertIn("No data files found", str(ctx.exception))
    
    def test_source_file_tracking(self):
        """Test that source files are tracked in sampled entries."""
        sampler = DataSampler(self.temp_path)
        samples = sampler.sample(n=2, strategy=SamplingStrategy.SEQUENTIAL)
        
        # Check that _source_file is added
        for sample in samples:
            self.assertIn("_source_file", sample)
            self.assertTrue(sample["_source_file"].endswith(".jsonl") or 
                          sample["_source_file"].endswith(".jsonl.gz"))
    
    def test_get_statistics(self):
        """Test statistics generation."""
        sampler = DataSampler(self.temp_path)
        stats = sampler.get_statistics()
        
        self.assertIn("total_files", stats)
        self.assertIn("total_entries", stats)
        self.assertIn("file_types", stats)
        self.assertIn("files", stats)
        
        # Check file type counts
        self.assertEqual(stats["file_types"].get(".jsonl", 0), 2)  # data.jsonl and nested.jsonl
        self.assertEqual(stats["file_types"].get(".jsonl.gz", 0), 1)  # data.jsonl.gz
        
        # Check total entries (5 + 5 + 1 from nested)
        self.assertEqual(stats["total_entries"], 11)
    
    @patch('utils.data_sampler.Console')
    def test_display_entries_rich(self, mock_console):
        """Test rich display format."""
        sampler = DataSampler(self.jsonl_file)
        samples = sampler.sample(n=2, strategy=SamplingStrategy.FIRST)
        
        sampler.display_entries(samples, format="rich")
        
        # Verify console print was called
        self.assertTrue(mock_console.return_value.print.called)
    
    def test_display_entries_json(self):
        """Test JSON display format."""
        sampler = DataSampler(self.jsonl_file)
        samples = sampler.sample(n=1, strategy=SamplingStrategy.FIRST)
        
        # Capture output
        from io import StringIO
        import sys
        old_stdout = sys.stdout
        sys.stdout = mystdout = StringIO()
        
        sampler.display_entries(samples, format="json")
        
        output = mystdout.getvalue()
        sys.stdout = old_stdout
        
        self.assertIn("Entry 1", output)
        self.assertIn('"id": "entry1"', output)
    
    @patch('utils.data_sampler.Console')
    def test_display_entries_table(self, mock_console):
        """Test table display format."""
        sampler = DataSampler(self.jsonl_file)
        samples = sampler.sample(n=2, strategy=SamplingStrategy.FIRST)
        
        sampler.display_entries(samples, format="table")
        
        # Verify console print was called with a table
        self.assertTrue(mock_console.return_value.print.called)
    
    def test_max_text_length(self):
        """Test text truncation with max_text_length."""
        # Create entry with long text
        long_text = "x" * 1000
        long_entry = [{"id": "long", "text": long_text}]
        
        sampler = DataSampler(self.jsonl_file)
        
        # Test with JSON format
        from io import StringIO
        import sys
        old_stdout = sys.stdout
        sys.stdout = mystdout = StringIO()
        
        sampler.display_entries(long_entry, format="json", max_text_length=100)
        
        output = mystdout.getvalue()
        sys.stdout = old_stdout
        
        # Original JSON should not be truncated
        self.assertIn(long_text, output)
    
    def test_verbose_mode(self):
        """Test verbose output mode."""
        sampler = DataSampler(self.temp_path, verbose=True)
        
        # Should not raise any errors
        files = sampler._find_data_files()
        self.assertGreater(len(files), 0)
        
        samples = sampler.sample(n=2, strategy=SamplingStrategy.RANDOM)
        self.assertEqual(len(samples), 2)


class TestCLI(unittest.TestCase):
    """Test command-line interface."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)
        
        # Create test data
        test_file = self.temp_path / "test.jsonl"
        with open(test_file, 'w') as f:
            json.dump({"id": "test1", "value": 100}, f)
            f.write('\n')
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    @patch('sys.argv', ['data_sampler.py', '--help'])
    def test_help_message(self):
        """Test that help message works."""
        from utils.data_sampler import main
        
        with self.assertRaises(SystemExit) as ctx:
            main()
        
        # Help should exit with code 0
        self.assertEqual(ctx.exception.code, 0)
    
    def test_main_function(self):
        """Test main function with various arguments."""
        from utils.data_sampler import main
        import sys
        
        # Test basic sampling
        old_argv = sys.argv
        sys.argv = [
            'data_sampler.py',
            str(self.temp_path),
            '-n', '1',
            '-s', 'sequential'
        ]
        
        try:
            # Should execute without error
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv
    
    def test_stats_mode(self):
        """Test statistics mode."""
        from utils.data_sampler import main
        import sys
        
        old_argv = sys.argv
        sys.argv = [
            'data_sampler.py',
            str(self.temp_path),
            '--stats'
        ]
        
        try:
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv
    
    def test_error_handling(self):
        """Test error handling in CLI."""
        from utils.data_sampler import main
        import sys
        
        old_argv = sys.argv
        sys.argv = [
            'data_sampler.py',
            '/nonexistent/path'
        ]
        
        try:
            result = main()
            self.assertEqual(result, 1)
        finally:
            sys.argv = old_argv


if __name__ == '__main__':
    unittest.main()