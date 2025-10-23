#!/usr/bin/env python3
"""
PROMPT BUILDER: Template Engine for Dynamic Prompt Generation

PIPELINE POSITION: Core template processor for all pipeline stages
- Input: Templates + chunk content + variables
- Output: Filled prompts ready for API batch requests

WHAT IT DOES:
1. Loads prompt templates from prompts/ directory (Python files)
2. Combines chunk content with sampled variables from variable_loader
3. Fills template placeholders to create complete system/user prompts
4. Validates required variables and handles template errors

KEY FEATURES:
- Dynamic Python template loading (not static strings)
- Parallel prompt building for high-performance batch processing
- Variable validation and error reporting
- Chunk ID tracking throughout pipeline
- Template introspection and debugging tools

USE CASES:
- Round 1: Fill instruction generation templates with personas + chunks
- Round 2+: Fill evaluation templates with context + previous results
- Any Round: Process large batches efficiently with parallel workers
- Testing: Validate templates and variable combinations

EXAMPLE WORKFLOWS:

# Round 1: Instruction generation
builder = PromptBuilder()
builder.load_template("persona", "prompts/persona.py")

chunk_variable_pairs = [
    {
        'chunk_content': 'Buffer overflow vulnerabilities...',
        'variables': {'persona': 'CISO asking'},
        'chunk_id': 'chunk_00000001'
    }
]

filled_prompts = builder.build_prompts_parallel("persona", chunk_variable_pairs)

# Round 2: Grounding evaluation  
builder.load_template("grounding_evaluation", "prompts/grounding_evaluation.py")
# chunk_variable_pairs now include context + instruction + grounded_answer
evaluation_prompts = builder.build_prompts_parallel("grounding_evaluation", pairs)

TEMPLATE FORMAT:
Templates are Python files with SYSTEM_PROMPT and user_prompt variables:
```python
# prompts/persona.py
SYSTEM_PROMPT = "You are a security expert..."
user_prompt = "Context: {context}\\nPersona: {persona}\\nGenerate instruction-answer pair."
```
"""

import importlib.util
import logging
import re
from pathlib import Path
from typing import Dict, Any, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PromptBuilder:
    """Build prompts by combining templates with variables and content"""
    
    def __init__(self):
        self.templates = {}  # template_name -> template_data
    
    def load_template(self, template_name: str, file_path: str) -> None:
        """
        Load a prompt template from Python file
        
        Args:
            template_name: Name to use for this template
            file_path: Path to Python file containing template
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Template file not found: {file_path}")
        
        try:
            # Load Python module dynamically
            spec = importlib.util.spec_from_file_location(template_name, file_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # Extract template components
            template_data = {
                "system_prompt": getattr(module, 'SYSTEM_PROMPT', ''),
                "user_prompt": getattr(module, 'user_prompt', ''),
                "required_variables": self._extract_required_variables(module),
                "file_path": str(file_path)
            }
            
            self.templates[template_name] = template_data
            logger.info(f"Loaded template '{template_name}' from {file_path}")
            logger.debug(f"Required variables: {template_data['required_variables']}")
            
        except Exception as e:
            logger.error(f"Failed to load template from {file_path}: {e}")
            raise
    
    def _extract_required_variables(self, module) -> List[str]:
        """Extract required variables from template strings"""
        variables = set()
        
        # Check system prompt
        if hasattr(module, 'SYSTEM_PROMPT'):
            variables.update(self._find_variables_in_string(module.SYSTEM_PROMPT))
        
        # Check user prompt
        if hasattr(module, 'user_prompt'):
            variables.update(self._find_variables_in_string(module.user_prompt))
        
        return sorted(list(variables))
    
    def _find_variables_in_string(self, text: str) -> List[str]:
        """Find {variable} placeholders in text"""
        if not isinstance(text, str):
            return []
        return re.findall(r'\{(\w+)\}', text)
    
    def build_prompt(self, template_name: str, chunk_content: str, variables: Dict[str, str]) -> Dict[str, str]:
        """
        Build complete prompt by filling template with variables
        
        Args:
            template_name: Name of template to use
            chunk_content: Content from chunk (will be available as 'text' variable)
            variables: Dictionary of variable values to fill in template
            
        Returns:
            Dictionary with 'system_prompt' and 'user_prompt' filled
        """
        if template_name not in self.templates:
            raise KeyError(f"Template '{template_name}' not loaded")
        
        template_data = self.templates[template_name]
        
        # Add chunk content to variables (make available as 'text', 'content', and legacy 'context')
        all_variables = variables.copy()
        all_variables['text'] = chunk_content
        all_variables['content'] = chunk_content  # Legacy support
        all_variables['context'] = chunk_content  # Legacy support
        
        # Validate required variables
        missing_vars = self._check_missing_variables(template_name, all_variables)
        if missing_vars:
            raise ValueError(f"Missing required variables for template '{template_name}': {missing_vars}")
        
        try:
            # Fill templates
            filled_system = template_data["system_prompt"].format(**all_variables) if template_data["system_prompt"] else ""
            filled_user = template_data["user_prompt"].format(**all_variables) if template_data["user_prompt"] else ""
            
            return {
                "system_prompt": filled_system,
                "user_prompt": filled_user,
                "template_name": template_name,
                "variables_used": all_variables
            }
            
        except KeyError as e:
            logger.error(f"Template formatting failed for '{template_name}': {e}")
            logger.error(f"Available variables: {list(all_variables.keys())}")
            logger.error(f"Required variables: {template_data['required_variables']}")
            raise ValueError(f"Template variable error: {e}")
    
    def _check_missing_variables(self, template_name: str, variables: Dict[str, str]) -> List[str]:
        """Check for missing required variables"""
        template_data = self.templates[template_name]
        required = set(template_data["required_variables"])
        provided = set(variables.keys())
        
        return sorted(list(required - provided))
    
    def validate_template(self, template_name: str, variables: Dict[str, str]) -> Dict[str, Any]:
        """
        Validate that template can be filled with provided variables
        
        Returns:
            Dictionary with validation results
        """
        if template_name not in self.templates:
            return {"valid": False, "error": f"Template '{template_name}' not loaded"}
        
        missing_vars = self._check_missing_variables(template_name, variables)
        
        return {
            "valid": len(missing_vars) == 0,
            "missing_variables": missing_vars,
            "required_variables": self.templates[template_name]["required_variables"],
            "provided_variables": list(variables.keys())
        }
    
    def get_template_info(self, template_name: str) -> Dict[str, Any]:
        """Get information about a loaded template"""
        if template_name not in self.templates:
            raise KeyError(f"Template '{template_name}' not loaded")
        
        template_data = self.templates[template_name]
        return {
            "name": template_name,
            "required_variables": template_data["required_variables"],
            "has_system_prompt": bool(template_data["system_prompt"]),
            "has_user_prompt": bool(template_data["user_prompt"]),
            "file_path": template_data["file_path"]
        }
    
    def list_loaded_templates(self) -> List[str]:
        """Get list of all loaded template names"""
        return list(self.templates.keys())
    
    def build_prompts_parallel(self, template_name: str, chunk_variable_pairs: List[Dict[str, Any]], 
                              max_workers: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Build multiple prompts in parallel for better performance
        
        **Input**:
        - template_name: Name of template to use (e.g., "persona")
        - chunk_variable_pairs: List of dictionaries, each containing:
          - 'chunk_content': Text content from a chunk
          - 'variables': Dictionary of variables for this chunk  
          - 'chunk_id': ID of the chunk (for tracking)
        - max_workers: Number of parallel workers (default: CPU count)
        
        **Output**:
        - List of dictionaries, each containing:
          - 'system_prompt': Filled system prompt
          - 'user_prompt': Filled user prompt  
          - 'template_name': Template used
          - 'chunk_id': Original chunk ID
          - 'variables_used': Variables that were used
        
        **Example Input**:
        ```
        chunk_variable_pairs = [
            {
                'chunk_content': 'Buffer overflow vulnerabilities occur when...',
                'variables': {'persona': 'Make the instruction such that a CISO is asking'},
                'chunk_id': 'chunk_00000001'
            },
            {
                'chunk_content': 'SQL injection attacks target database...',
                'variables': {'persona': 'Make the instruction such that a security analyst is inquiring about'}, 
                'chunk_id': 'chunk_00000002'
            }
        ]
        ```
        
        **Example Output**:
        ```
        [
            {
                'system_prompt': 'You are a security / cybersecurity AI expert...',
                'user_prompt': 'I\'d love a instruction-answer pair. Make the instruction such that a CISO is asking...',
                'template_name': 'persona',
                'chunk_id': 'chunk_00000001',
                'variables_used': {'persona': 'Make the instruction such that a CISO is asking', 'text': 'Buffer overflow...'}
            },
            { ... }  # Same structure for chunk_00000002
        ]
        ```
        """
        if not chunk_variable_pairs:
            logger.warning("No chunk-variable pairs provided")
            return []
        
        start_time = time.time()
        total_chunks = len(chunk_variable_pairs)
        
        logger.info(f"Building {total_chunks} prompts in parallel using template '{template_name}'")
        
        # Use CPU count if max_workers not specified
        if max_workers is None:
            import os
            max_workers = min(total_chunks, os.cpu_count() or 4)
        
        results = []
        successful = 0
        failed = 0
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_chunk = {
                executor.submit(self._build_single_prompt_safe, template_name, pair): pair 
                for pair in chunk_variable_pairs
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_chunk):
                chunk_pair = future_to_chunk[future]
                chunk_id = chunk_pair.get('chunk_id', 'unknown')
                
                try:
                    result = future.result()
                    if result is not None:
                        results.append(result)
                        successful += 1
                    else:
                        failed += 1
                        logger.error(f"Failed to build prompt for chunk {chunk_id}")
                        
                except Exception as e:
                    failed += 1
                    logger.error(f"Exception building prompt for chunk {chunk_id}: {e}")
        
        # Sort results by chunk_id to maintain consistent ordering
        results.sort(key=lambda x: x.get('chunk_id', ''))
        
        elapsed_time = time.time() - start_time
        logger.info(f"Parallel prompt building completed:")  
        logger.info(f"  Total: {total_chunks}, Successful: {successful}, Failed: {failed}")
        logger.info(f"  Time: {elapsed_time:.2f}s, Rate: {successful/elapsed_time:.1f} prompts/sec")
        logger.info(f"  Workers used: {max_workers}")
        
        return results
    
    def _build_single_prompt_safe(self, template_name: str, chunk_pair: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Safely build a single prompt (used by parallel processor)
        
        Returns None if building fails, otherwise returns filled prompt dictionary
        """
        try:
            chunk_content = chunk_pair['chunk_content']
            variables = chunk_pair['variables']
            chunk_id = chunk_pair.get('chunk_id', 'unknown')
            
            # Build the prompt using existing method
            result = self.build_prompt(template_name, chunk_content, variables)
            
            # Add chunk ID for tracking
            result['chunk_id'] = chunk_id
            
            return result
            
        except Exception as e:
            logger.error(f"Error building prompt for chunk {chunk_pair.get('chunk_id', 'unknown')}: {e}")
            return None

    def debug_print_templates(self) -> None:
        """Print debug information about all loaded templates"""
        print("\n=== Loaded Templates ===")
        for name in self.templates.keys():
            info = self.get_template_info(name)
            print(f"Template: {name}")
            print(f"  Required variables: {info['required_variables']}")
            print(f"  Has system prompt: {info['has_system_prompt']}")
            print(f"  Has user prompt: {info['has_user_prompt']}")
            print(f"  File: {info['file_path']}")
            print()


def main():
    """Test the prompt builder"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test prompt builder')
    parser.add_argument('--template', help='Template file to load (format: name:path)')
    parser.add_argument('--content', default='Sample chunk content', help='Chunk content to use')
    parser.add_argument('--variable', action='append', help='Variable to set (format: name:value)')
    
    args = parser.parse_args()
    
    if not args.template:
        print("No template specified. Use --template name:path")
        return 1
    
    # Create builder
    builder = PromptBuilder()
    
    # Load template
    name, path = args.template.split(':', 1)
    try:
        builder.load_template(name, path)
    except Exception as e:
        print(f"Failed to load template: {e}")
        return 1
    
    # Parse variables
    variables = {}
    if args.variable:
        for var_spec in args.variable:
            if ':' not in var_spec:
                print(f"Invalid variable spec: {var_spec}. Use format name:value")
                continue
            var_name, var_value = var_spec.split(':', 1)
            variables[var_name] = var_value
    
    # Debug print
    builder.debug_print_templates()
    
    # Validate
    validation = builder.validate_template(name, variables)
    print(f"=== Validation ===")
    print(f"Valid: {validation['valid']}")
    if not validation['valid']:
        print(f"Missing: {validation['missing_variables']}")
        return 1
    
    # Build prompt
    try:
        result = builder.build_prompt(name, args.content, variables)
        print(f"=== Built Prompt ===")
        print(f"System prompt: {result['system_prompt'][:200]}...")
        print(f"User prompt: {result['user_prompt'][:200]}...")
    except Exception as e:
        print(f"Failed to build prompt: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())