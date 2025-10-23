"""
Tests for DataFrame validation functions in dataframe_core.py
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from processing.dataframe_core import validate_required_columns, validate_by_score


class TestValidateRequiredColumns:
    """Test validate_required_columns function"""
    
    def test_create_is_valid_column(self):
        """Test that is_valid column is created with default True"""
        # Test 1: Create DataFrame without is_valid column
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2'],
            'text': ['some text', 'more text', 'even more'],
            'score': [8.5, 6.0, 9.0]
        })
        
        # Test 2: Run validate_required_columns
        result_df = validate_required_columns(test_df, ['text'])
        
        # Test 3: Assert is_valid column exists
        assert 'is_valid' in result_df.columns
        
        # Test 4: Assert all rows are valid (no nulls)
        assert result_df['is_valid'].all()
        assert len(result_df) == 3
    
    def test_mark_nulls_as_invalid(self):
        """Test that rows with nulls are marked invalid"""
        # Test 1: Create DataFrame with some null values
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2', 'row_3'],
            'text': ['some text', None, 'more text', np.nan],  # row_1 and row_3 have nulls
            'answer': ['answer1', 'answer2', None, 'answer4'],  # row_2 has null
            'score': [8.5, 6.0, 9.0, 7.5]
        })
        
        # Test 2: Run validate_required_columns on text column
        result_df = validate_required_columns(test_df, ['text'])
        
        # Test 3: Assert is_valid column exists
        assert 'is_valid' in result_df.columns
        
        # Test 4: Assert correct rows marked invalid (row_1 and row_3)
        assert result_df.loc[0, 'is_valid'] == True  # row_0 valid
        assert result_df.loc[1, 'is_valid'] == False  # row_1 invalid (null text)
        assert result_df.loc[2, 'is_valid'] == True  # row_2 valid
        assert result_df.loc[3, 'is_valid'] == False  # row_3 invalid (NaN text)
    
    def test_multiple_required_columns(self):
        """Test validation with multiple required columns"""
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2'],
            'text': ['some text', None, 'more text'],  # row_1 has null
            'answer': ['answer1', 'answer2', None],  # row_2 has null
            'score': [8.5, 6.0, 9.0]
        })
        
        # Validate both text and answer columns
        result_df = validate_required_columns(test_df, ['text', 'answer'])
        
        # row_0 should be valid (no nulls)
        assert result_df.loc[0, 'is_valid'] == True
        # row_1 should be invalid (null text)
        assert result_df.loc[1, 'is_valid'] == False
        # row_2 should be invalid (null answer)
        assert result_df.loc[2, 'is_valid'] == False
    
    def test_exclude_columns_parameter(self):
        """Test that exclude_columns parameter works correctly"""
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2'],
            'text': ['some text', None, 'more text'],  # row_1 has null
            'metadata': [None, None, None],  # All nulls but should be excluded
            'score': [8.5, 6.0, 9.0]
        })
        
        # Test 5: Test with exclude_columns parameter
        result_df = validate_required_columns(
            test_df, 
            ['text', 'metadata'], 
            exclude_columns=['metadata']
        )
        
        # Only row_1 should be invalid (null text), metadata nulls ignored
        assert result_df.loc[0, 'is_valid'] == True
        assert result_df.loc[1, 'is_valid'] == False
        assert result_df.loc[2, 'is_valid'] == True
    
    def test_preserve_existing_is_valid(self):
        """Test that existing is_valid values are updated correctly"""
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2'],
            'text': ['some text', None, 'more text'],
            'is_valid': [False, True, True]  # Pre-existing is_valid column
        })
        
        result_df = validate_required_columns(test_df, ['text'])
        
        # row_0 should remain False (was already False)
        assert result_df.loc[0, 'is_valid'] == False
        # row_1 should become False (has null text)
        assert result_df.loc[1, 'is_valid'] == False
        # row_2 should remain True
        assert result_df.loc[2, 'is_valid'] == True


class TestValidateByScore:
    """Test validate_by_score function"""
    
    def test_min_score_validation(self):
        """Test validation with minimum score threshold"""
        # Test 1: Create DataFrame with score column
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2', 'row_3'],
            'text': ['text1', 'text2', 'text3', 'text4'],
            'score': [8.5, 6.0, 9.0, 7.0]
        })
        
        # Test 2: Run validate_by_score with min_score=7.0
        result_df = validate_by_score(test_df, 'score', min_score=7.0)
        
        # Test 3: Assert correct rows marked invalid
        assert result_df.loc[0, 'is_valid'] == True  # 8.5 >= 7.0
        assert result_df.loc[1, 'is_valid'] == False  # 6.0 < 7.0
        assert result_df.loc[2, 'is_valid'] == True  # 9.0 >= 7.0
        assert result_df.loc[3, 'is_valid'] == True  # 7.0 >= 7.0
    
    def test_min_and_max_score_validation(self):
        """Test validation with both min and max score thresholds"""
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2', 'row_3'],
            'text': ['text1', 'text2', 'text3', 'text4'],
            'score': [8.5, 6.0, 9.5, 7.0]
        })
        
        # Test 4: Test with both min and max score
        result_df = validate_by_score(test_df, 'score', min_score=7.0, max_score=9.0)
        
        assert result_df.loc[0, 'is_valid'] == True  # 8.5 in [7.0, 9.0]
        assert result_df.loc[1, 'is_valid'] == False  # 6.0 < 7.0
        assert result_df.loc[2, 'is_valid'] == False  # 9.5 > 9.0
        assert result_df.loc[3, 'is_valid'] == True  # 7.0 in [7.0, 9.0]
    
    def test_existing_is_valid_column(self):
        """Test behavior when is_valid already exists"""
        # Test 5: Test behavior when is_valid already exists
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2'],
            'text': ['text1', 'text2', 'text3'],
            'score': [8.5, 6.0, 9.0],
            'is_valid': [False, True, True]  # Pre-existing values
        })
        
        result_df = validate_by_score(test_df, 'score', min_score=7.0)
        
        # row_0 should remain False (was already False, even though score is valid)
        assert result_df.loc[0, 'is_valid'] == False
        # row_1 should become False (score < 7.0)
        assert result_df.loc[1, 'is_valid'] == False
        # row_2 should remain True
        assert result_df.loc[2, 'is_valid'] == True
    
    def test_missing_score_column(self):
        """Test handling of missing score column"""
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1'],
            'text': ['text1', 'text2']
            # No score column
        })
        
        # Should return DataFrame unchanged (with warning logged)
        result_df = validate_by_score(test_df, 'score', min_score=7.0)
        
        # DataFrame should be unchanged
        assert 'is_valid' not in result_df.columns
        assert result_df.equals(test_df)
    
    def test_non_numeric_scores(self):
        """Test handling of non-numeric score values"""
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1', 'row_2', 'row_3'],
            'text': ['text1', 'text2', 'text3', 'text4'],
            'score': [8.5, 'invalid', 9.0, None]  # row_1 has string, row_3 has None
        })
        
        result_df = validate_by_score(test_df, 'score', min_score=7.0)
        
        assert result_df.loc[0, 'is_valid'] == True  # 8.5 >= 7.0
        assert result_df.loc[1, 'is_valid'] == False  # 'invalid' is non-numeric
        assert result_df.loc[2, 'is_valid'] == True  # 9.0 >= 7.0
        # row_3 with None/NaN is tricky - pandas considers it as NaN which fails comparison
        # Our implementation should handle this
    
    def test_create_is_valid_if_missing(self):
        """Test that is_valid column is created if missing"""
        test_df = pd.DataFrame({
            'row_id': ['row_0', 'row_1'],
            'score': [8.5, 6.0]
        })
        
        result_df = validate_by_score(test_df, 'score', min_score=7.0)
        
        # is_valid should be created
        assert 'is_valid' in result_df.columns
        assert result_df.loc[0, 'is_valid'] == True
        assert result_df.loc[1, 'is_valid'] == False


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])