#!/usr/bin/env python3
"""
BATCH REQUEST BUILDER: API Request Formatter for All Pipeline Stages

PIPELINE POSITION: Final step before API submission in any pipeline stage
- Input: Filled prompts from prompt_builder
- Output: API-ready JSONL batch files + metadata files

WHAT IT DOES:
1. Converts filled prompts into Direct Gemini API or Vertex AI batch format
2. Creates JSONL files with proper API request structure
3. Handles request IDs, metadata tracking, and file size limits
4. Separates API requests from internal metadata for clean submission

KEY FEATURES:
- Dual API support: Direct Gemini API (google-genai) or Vertex AI
- Smart file splitting based on character limits (35M default)
- Metadata preservation for result mapping back to chunks
- Request ID generation and tracking
- Debug tools for request validation

USE CASES:
- Round 1: Convert instruction generation prompts to API requests
- Round 2+: Convert evaluation prompts to API requests  
- Large Batches: Split into multiple files within API limits
- Any Round: Maintain traceability from chunks → requests → results

EXAMPLE WORKFLOWS:

# Round 1: Instruction generation (automatic splitting)
builder = BatchRequestBuilder(model_name="gemini-2.5-flash-lite", api_type="direct")
parts = builder.build_batch(filled_prompts_from_prompt_builder, max_tokens_per_file=5_000_000)
saved_files = builder.save_part_files(parts, "outputs/instruction_requests")

# Round 2: Evaluation (automatic splitting)
builder = BatchRequestBuilder(model_name="gemini-2.5-flash-lite", api_type="direct")
eval_parts = builder.build_batch(evaluation_prompts)  # Uses default 5M token limit
saved_files = builder.save_part_files(eval_parts, "outputs/evaluation_requests")

# Manual splitting with custom limits (advanced usage)
batch_parts = builder.build_batch_with_splitting(prompts, max_tokens_per_file=10_000_000)
saved_files = builder.save_multiple_batch_files(batch_parts, "outputs", "custom_batch")

OUTPUT FILES:
- Single batch: {name}.jsonl + {name}.metadata.jsonl 
- Multi-part: {name}_part_000.jsonl, {name}_part_001.jsonl, etc. + corresponding .metadata.jsonl files
- All files ready for upload with clean API format
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BatchRequestBuilder:
    """Build batch requests from filled prompts for Direct Gemini API or Vertex AI"""
    
    def __init__(self, model_name: str = "gemini-2.5-flash", api_type: str = "vertex", 
                 generation_config: Optional[Dict[str, Any]] = None):
        """
        Initialize BatchRequestBuilder
        
        Args:
            model_name: Name of the Gemini model to use
            api_type: "vertex" for Vertex AI, "direct" for Direct Gemini API (default: vertex)
            generation_config: Dict with temperature, top_p, etc. Defaults to temperature=0.7, top_p=0.9
        """
        self.model_name = model_name
        self.api_type = api_type
        self.request_counter = 0
        
        # Set default generation config if none provided
        if generation_config is None:
            self.generation_config = {"temperature": 0.7, "topP": 0.9}
        else:
            self.generation_config = {
                "temperature": generation_config.get("temperature", 0.7),
                "topP": generation_config.get("top_p", 0.9)  # Note: config uses "top_p", API uses "topP"
            }
            # Add maxOutputTokens if specified
            if "maxOutputTokens" in generation_config:
                self.generation_config["maxOutputTokens"] = generation_config["maxOutputTokens"]
    
    def build_batch(
        self, 
        prompt_data_list: List[Dict[str, Any]], 
        max_tokens_per_file: int = 5_000_000
    ) -> List[List[Dict[str, Any]]]:
        """
        Build batch requests with automatic splitting (always returns list of batches)
        
        Args:
            prompt_data_list: List of dictionaries with:
                - system_prompt: System prompt text
                - user_prompt: User prompt text  
                - chunk_id: ID of source chunk
                - metadata: Additional metadata
            max_tokens_per_file: Maximum tokens per part file (default: 5M tokens)
                
        Returns:
            List of parts (even if only one part, returns [[requests]])
        """
        # Always use token-based splitting - this ensures consistent behavior
        return self.build_parts_with_splitting(
            prompt_data_list,
            max_tokens_per_part=max_tokens_per_file
        )
    
    def build_direct_batch(self, prompt_data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Build Direct Gemini API batch requests"""
        batch_requests = []
        
        for prompt_data in prompt_data_list:
            request = self._create_direct_request(prompt_data)
            batch_requests.append(request)
            self.request_counter += 1
        
        logger.info(f"Built {len(batch_requests)} Direct Gemini API batch requests")
        return batch_requests
    
    def build_vertex_batch(self, prompt_data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Build Vertex AI batch requests from list of prompt data
        
        Args:
            prompt_data_list: List of dictionaries with:
                - system_prompt: System prompt text
                - user_prompt: User prompt text  
                - chunk_id: ID of source chunk
                - metadata: Additional metadata
                
        Returns:
            List of Vertex AI request dictionaries
        """
        batch_requests = []
        
        for prompt_data in prompt_data_list:
            request = self._create_vertex_request(prompt_data)
            batch_requests.append(request)
            self.request_counter += 1
        
        logger.info(f"Built {len(batch_requests)} Vertex AI batch requests")
        return batch_requests
    
    def build_gemini_batch(self, prompt_data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Backward compatibility method - delegates to build_batch
        """
        logger.warning("build_gemini_batch is deprecated, use build_batch instead")
        return self.build_batch(prompt_data_list)
    
    def _create_direct_request(self, prompt_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create individual Direct Gemini API request"""
        
        # Use chunk_id if available, otherwise generate request ID
        if 'chunk_id' in prompt_data and prompt_data['chunk_id']:
            request_id = prompt_data['chunk_id']
        else:
            request_id = f"request_{self.request_counter:08d}"
        
        # Build conversation messages
        messages = []
        
        # For Direct API, we can include system message directly
        if prompt_data.get("system_prompt"):
            messages.append({
                "role": "user",
                "parts": [{"text": prompt_data["system_prompt"]}]
            })
        
        # Add user prompt
        if prompt_data.get("user_prompt"):
            messages.append({
                "role": "user",
                "parts": [{"text": prompt_data["user_prompt"]}]
            })
        
        # Create Direct API request format (new google-genai batch format)
        direct_request = {
            "key": request_id,
            "request": {
                "contents": messages,
                "generationConfig": self.generation_config
            }
        }
        
        # Store metadata for later matching (not sent to API)
        direct_request["_metadata"] = {
            "chunk_id": prompt_data.get("chunk_id"),
            "template_name": prompt_data.get("template_name"),
            "variables_used": prompt_data.get("variables_used", {}),
            "request_id": request_id
        }
        
        return direct_request
    
    def _create_vertex_request(self, prompt_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create individual Vertex AI API request"""
        
        # Use chunk_id if available, otherwise generate request ID
        if 'chunk_id' in prompt_data and prompt_data['chunk_id']:
            request_id = prompt_data['chunk_id']
        else:
            request_id = f"request_{self.request_counter:08d}"
        
        # Build conversation messages (same as Gemini format)
        messages = []
        
        # Add system prompt if present
        if prompt_data.get("system_prompt"):
            messages.append({
                "role": "user",
                "parts": [{"text": prompt_data["system_prompt"]}]
            })
        
        # Add user prompt
        if prompt_data.get("user_prompt"):
            messages.append({
                "role": "user", 
                "parts": [{"text": prompt_data["user_prompt"]}]
            })
        
        # Create Vertex AI request format
        vertex_request = {
            "request": {
                "contents": messages,
                "generationConfig": self.generation_config
            },
            "custom_id": request_id
        }
        
        # Store metadata for later matching (not sent to API)
        vertex_request["_metadata"] = {
            "chunk_id": prompt_data.get("chunk_id"),
            "template_name": prompt_data.get("template_name"),
            "variables_used": prompt_data.get("variables_used", {}),
            "request_id": request_id
        }
        
        return vertex_request
    
    def estimate_request_characters(self, prompt_data: Dict[str, Any]) -> int:
        """
        Estimate character count for a single request
        
        Args:
            prompt_data: Dictionary with system_prompt and user_prompt
            
        Returns:
            Estimated character count for this request
        """
        char_count = 0
        
        # Count system prompt characters
        if prompt_data.get("system_prompt"):
            char_count += len(prompt_data["system_prompt"])
        
        # Count user prompt characters  
        if prompt_data.get("user_prompt"):
            char_count += len(prompt_data["user_prompt"])
        
        # Add overhead for JSON structure (approximately 200 characters)
        char_count += 200
        
        return char_count
    
    def estimate_request_tokens(self, prompt_data: Dict[str, Any]) -> int:
        """
        Estimate token count for a single request using 4 characters = 1 token approximation
        
        Args:
            prompt_data: Dictionary with system_prompt and user_prompt
            
        Returns:
            Estimated token count for this request
        """
        char_count = self.estimate_request_characters(prompt_data)
        # Convert characters to tokens (4 chars = 1 token approximation)
        token_count = char_count // 4
        return max(1, token_count)  # Ensure at least 1 token per request
    
    def build_parts_with_splitting(
        self, 
        prompt_data_list: List[Dict[str, Any]], 
        max_tokens_per_part: int = 5_000_000
    ) -> List[List[Dict[str, Any]]]:
        """
        Build requests split into multiple parts based on token limits
        
        Args:
            prompt_data_list: List of prompt data dictionaries
            max_tokens_per_part: Maximum tokens per part file (default: 5M)
            
        Returns:
            List of parts, each under the specified token limit
        """
        logger.info(f"Building requests with TOKEN splitting (max {max_tokens_per_part:,} tokens per part)")
        
        parts = []
        current_part = []
        current_token_count = 0
        
        for prompt_data in prompt_data_list:
            # Estimate token count for this request
            request_tokens = self.estimate_request_tokens(prompt_data)
            
            # If adding this request exceeds limit and current part isn't empty, start new part
            if current_token_count + request_tokens > max_tokens_per_part and current_part:
                # Finish current part
                logger.info(f"Part {len(parts)}: {len(current_part)} requests, {current_token_count:,} tokens")
                parts.append(current_part)
                
                # Start new part
                current_part = []
                current_token_count = 0
            
            # Build the actual request
            if self.api_type == "direct":
                request = self._create_direct_request(prompt_data)
            else:
                request = self._create_vertex_request(prompt_data)
            
            current_part.append(request)
            current_token_count += request_tokens
            self.request_counter += 1
        
        # Add final part if it has content
        if current_part:
            logger.info(f"Part {len(parts)}: {len(current_part)} requests, {current_token_count:,} tokens")
            parts.append(current_part)
        
        logger.info(f"Created {len(parts)} parts with total {len(prompt_data_list)} requests")
        return parts
    
    def save_multiple_batch_files(
        self, 
        batch_parts: List[List[Dict[str, Any]]], 
        output_dir: str = "outputs", 
        base_name: str = "batch_part"
    ) -> List[str]:
        """
        Save multiple batch parts to separate files
        
        Args:
            batch_parts: List of batch request lists
            output_dir: Directory to save files
            base_name: Base name for files (will add _000, _001, etc.)
            
        Returns:
            List of saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        saved_files = []
        
        for i, batch_requests in enumerate(batch_parts):
            file_path = output_dir / f"{base_name}_{i:03d}.jsonl"
            saved_path = self.save_batch_file(batch_requests, str(file_path))
            saved_files.append(saved_path)
        
        logger.info(f"Saved {len(batch_parts)} batch files to {output_dir}")
        return saved_files
    
    def save_part_files(
        self, 
        parts: List[List[Dict[str, Any]]], 
        output_base_path: str
    ) -> List[str]:
        """
        Save parts to files (single file if only one part, multiple if more)
        
        Args:
            parts: List of request lists from build_batch()
            output_base_path: Base path like "outputs/requests" (extension added automatically)
            
        Returns:
            List of saved file paths
        """
        if len(parts) == 1:
            # Single part - save as single file for backward compatibility
            output_path = f"{output_base_path}.jsonl"
            saved_path = self.save_part_file(parts[0], output_path)
            logger.info(f"Single part saved to: {saved_path}")
            return [saved_path]
        else:
            # Multiple parts - save as numbered parts
            saved_files = []
            for i, part_requests in enumerate(parts):
                output_path = f"{output_base_path}_part_{i:03d}.jsonl"
                saved_path = self.save_part_file(part_requests, output_path)
                saved_files.append(saved_path)
            
            logger.info(f"Multiple parts saved: {len(saved_files)} parts")
            return saved_files

    # Backward compatibility methods
    def save_batch_files(self, parts: List[List[Dict[str, Any]]], output_base_path: str) -> List[str]:
        """Backward compatibility - calls save_part_files"""
        return self.save_part_files(parts, output_base_path)

    def save_part_file(self, requests: List[Dict[str, Any]], output_path: str) -> str:
        """
        Save part requests to JSONL file for API submission
        
        Args:
            requests: List of API request dictionaries
            output_path: Path to save JSONL file
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Separate API requests from metadata
        api_requests = []
        metadata_file = output_path.with_suffix('.metadata.jsonl')
        
        with open(output_path, 'w', encoding='utf-8') as api_file, \
             open(metadata_file, 'w', encoding='utf-8') as meta_file:
            
            for request in requests:
                # Extract metadata before saving API request
                if isinstance(request, dict):
                    metadata = request.pop("_metadata", {})
                else:
                    metadata = {}
                
                # Write API request (for submission)
                api_file.write(json.dumps(request) + '\n')
                
                # Write metadata (for later matching)
                meta_file.write(json.dumps(metadata) + '\n')
        
        logger.info(f"Saved {len(requests)} requests to {output_path}")
        logger.info(f"Saved metadata to {metadata_file}")
        
        return str(output_path)

    # Backward compatibility method
    def save_batch_file(self, requests: List[Dict[str, Any]], output_path: str) -> str:
        """Backward compatibility - calls save_part_file"""
        return self.save_part_file(requests, output_path)
    
    def load_batch_metadata(self, batch_file_path: str) -> List[Dict[str, Any]]:
        """Load metadata for a batch file"""
        metadata_file = Path(batch_file_path).with_suffix('.metadata.jsonl')
        
        if not metadata_file.exists():
            logger.warning(f"Metadata file not found: {metadata_file}")
            return []
        
        metadata_list = []
        with open(metadata_file, 'r', encoding='utf-8') as f:
            for line in f:
                metadata_list.append(json.loads(line))
        
        return metadata_list
    
    
    def debug_print_request(self, request: Dict[str, Any]) -> None:
        """Print debug information about a request"""
        request_id = request.get('key') or request.get('custom_id', 'unknown')
        print(f"\n=== Request {request_id} ===")
        print(f"Model: {self.model_name}")
        print(f"API Type: {self.api_type}")
        
        # Handle all API formats
        if "request" in request and "key" in request:  # Direct API format (new)
            contents = request.get("request", {}).get("contents", [])
        elif "request" in request:  # Vertex AI format
            contents = request.get("request", {}).get("contents", [])
        else:  # Old Direct API format
            contents = request.get("body", {}).get("contents", [])
        
        for i, content in enumerate(contents):
            role = content.get("role", "unknown")
            text = content.get("parts", [{}])[0].get("text", "")
            preview = text[:100] + "..." if len(text) > 100 else text
            print(f"Message {i+1} ({role}): {preview}")
        
        if "_metadata" in request:
            metadata = request["_metadata"]
            print(f"Metadata: chunk_id={metadata.get('chunk_id')}, template={metadata.get('template_name')}")


# DataFrame-Centric Function (Simplified API)

def df_to_api_requests(
    df, 
    model_name: str = "gemini-2.5-flash-lite",
    api_type: str = "vertex",
    max_tokens_per_part: int = 5_000_000,
    output_dir: str = "outputs",
    base_name: str = "gemini_requests",
    generation_config: Optional[Dict[str, Any]] = None
):
    """
    Simple DataFrame-to-API-requests converter.
    Replaces the complex BatchRequestBuilder workflow for most use cases.
    
    Args:
        df: DataFrame with 'row_id' and 'prompt' columns
        model_name: Model to use for API requests
        api_type: "vertex" for Vertex AI or "direct" for Gemini API (default: vertex)
        max_tokens_per_part: Max tokens per output file
        output_dir: Directory to save files
        base_name: Base name for output files
        
    Returns:
        List of saved file paths
        
    Example:
        df = load_source_data_as_df('data/')
        df = add_sampled_columns(df, {'persona': ['CISO', 'Developer']})
        df = apply_template_to_df(df, 'prompts/persona.py')
        files = df_to_api_requests(df)
    """
    import pandas as pd
    
    # Validate required columns
    required_cols = ['row_id', 'prompt']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"DataFrame missing required columns: {missing_cols}")
    
    # Convert DataFrame to the format expected by BatchRequestBuilder
    prompt_data_list = []
    for _, row in df.iterrows():
        # Parse combined prompt back into system/user parts (simple heuristic)
        prompt_text = row['prompt']
        if "System:" in prompt_text and "User:" in prompt_text:
            parts = prompt_text.split("User:", 1)
            system_prompt = parts[0].replace("System:", "").strip()
            user_prompt = parts[1].strip()
        else:
            system_prompt = ""
            user_prompt = prompt_text
            
        prompt_data = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "chunk_id": row['row_id'],
            "template_name": "dataframe_template",
            "variables_used": {}  # Could extract this if needed
        }
        prompt_data_list.append(prompt_data)
    
    # Use existing BatchRequestBuilder
    builder = BatchRequestBuilder(model_name=model_name, api_type=api_type, generation_config=generation_config)
    
    # Build batch with automatic splitting
    if len(prompt_data_list) == 0:
        raise ValueError("No prompts to process")
        
    # Estimate if splitting is needed
    total_estimated_tokens = sum(builder.estimate_request_tokens(p) for p in prompt_data_list)
    
    if total_estimated_tokens <= max_tokens_per_part:
        # Single file - still need to pass max_tokens_per_part for correct logging
        parts = builder.build_batch(prompt_data_list, max_tokens_per_part)
        requests = parts[0]  # build_batch returns [[requests]], we need [requests]
        output_file = builder.save_batch_file(requests, f"{output_dir}/{base_name}.jsonl")
        logger.info(f"✅ DataFrame converted to single API batch: {output_file}")
        return [output_file]
    else:
        # Multiple files
        batch_parts = builder.build_batch(prompt_data_list, max_tokens_per_part)
        saved_files = builder.save_multiple_batch_files(batch_parts, output_dir, base_name)
        logger.info(f"✅ DataFrame converted to {len(saved_files)} API batch parts")
        return saved_files


def main():
    """Test the batch request builder"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test batch request builder')
    parser.add_argument('--model', default='gemini-2.5-flash', help='Model name')
    parser.add_argument('--output', default='outputs/test_batch.jsonl', help='Output file')
    
    args = parser.parse_args()
    
    # Create test data
    test_prompts = [
        {
            "system_prompt": "You are a cybersecurity expert.",
            "user_prompt": "Analyze this content: Sample cybersecurity text here...",
            "chunk_id": "chunk_00000001",
            "template_name": "persona",
            "variables_used": {"persona": "CISO asking"}
        },
        {
            "system_prompt": "You are a cybersecurity expert.",
            "user_prompt": "Analyze this content: Another sample text...",
            "chunk_id": "chunk_00000002", 
            "template_name": "persona",
            "variables_used": {"persona": "analyst inquiring"}
        }
    ]
    
    # Build batch
    builder = BatchRequestBuilder(args.model)
    requests = builder.build_gemini_batch(test_prompts)
    
    # Debug print first request
    if requests:
        builder.debug_print_request(requests[0])
    
    
    # Save batch file
    output_file = builder.save_batch_file(requests, args.output)
    print(f"\nSaved batch to: {output_file}")
    
    return 0


if __name__ == "__main__":
    exit(main())