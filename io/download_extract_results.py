#!/usr/bin/env python3
"""
API RESULTS DOWNLOADER: Download & Extract Structured Data from API

PIPELINE POSITION: Bridge between API processing and next pipeline stage
- Input: Completed batch job ID from Gemini API
- Output: Raw responses + extracted structured data

WHAT IT DOES:
1. Downloads completed batch results from Direct Gemini API
2. Extracts structured data using configurable patterns from YAML config
3. Saves both raw responses and extracted data for next pipeline stage
4. Handles API response parsing and error management

USE CASES:
- Download Round 1 instruction-answer generation results
- Download Round 2+ evaluation results (scores, analysis)
- Process API responses into structured format for analysis
- Prepare data for next evaluation round

EXAMPLE WORKFLOWS:

# Download Round 1 results (instruction-answer pairs)
python3 download_extract_results.py batches/abc123xyz --process --extraction-config extraction_configs/instruction_answer.yaml

# Download Round 2 results (grounding evaluation)  
python3 download_extract_results.py batches/def456uvw --process --extraction-config extraction_configs/grounding_evaluation.yaml

EXTRACTION:
- Requires --extraction-config parameter with YAML file defining patterns
- Supports any variable extraction based on config file patterns

OUTPUT FILES:
- outputs/batch_results_{job_id}_{timestamp}.jsonl (raw API responses)
- outputs/batch_results_{job_id}_{timestamp}.extracted.jsonl (structured data)
- outputs/batch_results_{job_id}_{timestamp}.info.json (job metadata)

REQUIREMENTS:
- GEMINI_API_KEY environment variable (or .env file)
- google-genai package installed
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, List

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from google import genai
except ImportError:
    print("Error: google-genai package not installed")
    print("Install with: pip install google-genai")
    sys.exit(1)

# Try to import Vertex AI packages
try:
    from google.cloud import storage
    VERTEX_AI_AVAILABLE = True
except ImportError:
    VERTEX_AI_AVAILABLE = False
    logger = logging.getLogger(__name__)
    # Will log warning later when logger is configured

# Try to load .env file if it exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # dotenv not installed, that's okay
    pass

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DirectGeminiResultsDownloader:
    """Download and process batch results from Direct Gemini API"""
    
    def __init__(self, api_key: Optional[str] = None, extraction_config: Optional[str] = None):
        """
        Initialize the Direct Gemini API results downloader
        
        Args:
            api_key: Gemini API key (or use GEMINI_API_KEY env var)
            extraction_config: Path to YAML config file for extraction patterns
        """
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not self.api_key:
            raise ValueError("API key required. Set GEMINI_API_KEY environment variable or pass api_key parameter")
        
        # Load extraction config if provided
        self.extraction_config = None
        if extraction_config:
            import yaml
            with open(extraction_config, 'r') as f:
                self.extraction_config = yaml.safe_load(f)
            logger.info(f"Loaded extraction config from: {extraction_config}")
        
        # Create the client
        self.client = genai.Client(api_key=self.api_key)
        logger.info("Initialized Direct Gemini API client")
    
    def download_batch_results(self, batch_job_name: str, output_dir: str = "outputs") -> Dict[str, Any]:
        """
        Download results from a completed batch job
        
        Args:
            batch_job_name: Name of the completed batch job
            output_dir: Directory to save results
            
        Returns:
            Dictionary with download information
        """
        logger.info(f"Downloading results for batch job: {batch_job_name}")
        
        try:
            # Get batch job status
            batch_job = self.client.batches.get(name=batch_job_name)
            
            logger.info(f"Batch Job: {batch_job.name}")
            logger.info(f"Display Name: {batch_job.display_name}")
            logger.info(f"State: {batch_job.state.name}")
            
            if batch_job.state.name != "JOB_STATE_SUCCEEDED":
                raise Exception(f"Batch job not completed successfully. State: {batch_job.state.name}")
            
            # Create output directory
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Generate output filename
            batch_id = batch_job_name.split('/')[-1]  # Extract ID from full name
            timestamp = int(time.time())
            results_filename = f"batch_results_{batch_id}_{timestamp}.jsonl"
            results_path = output_path / results_filename
            
            # Download results
            logger.info("Downloading batch results...")
            
            # The results are available in the batch job object
            if hasattr(batch_job, 'dest') and batch_job.dest:
                if hasattr(batch_job.dest, 'file_name') and batch_job.dest.file_name:
                    # Results are in a file - download it
                    logger.info(f"Results available in file: {batch_job.dest.file_name}")
                    
                    # Try to download the results file - handle the API bug with long filenames
                    file_name = batch_job.dest.file_name
                    logger.info(f"Attempting to download file: {file_name}")
                    
                    # Try different approaches to access the file
                    file_content = None
                    
                    # First try with the full filename
                    try:
                        file_content = self.client.files.download(file=file_name)
                        logger.info("Successfully downloaded using full filename")
                    except Exception as e1:
                        logger.warning(f"Failed with full filename: {e1}")
                        
                        # Try with just the ID part
                        try:
                            file_id = file_name
                            if file_id.startswith('files/'):
                                file_id = file_id[6:]  # Remove 'files/' prefix
                            
                            file_content = self.client.files.download(file=file_id)
                            logger.info("Successfully downloaded using file ID")
                        except Exception as e2:
                            logger.error(f"Failed with file ID: {e2}")
                            raise Exception(f"Cannot download file due to API limitation. File name too long: {file_name}")
                    
                    if not file_content:
                        raise Exception("Failed to download file content")
                    
                    # Save to local file
                    with open(results_path, 'wb') as f:
                        f.write(file_content)
                    
                    logger.info(f"Results downloaded to: {results_path}")
                    
                elif hasattr(batch_job.dest, 'inlined_responses') and batch_job.dest.inlined_responses:
                    # Results are inline - save them
                    logger.info("Results are inline - extracting responses")
                    
                    with open(results_path, 'w', encoding='utf-8') as f:
                        for i, inline_response in enumerate(batch_job.dest.inlined_responses):
                            # Create a JSONL entry for each response
                            result_entry = {
                                "custom_id": f"request_{i:08d}",  # Match our request IDs
                                "response": None,
                                "error": None
                            }
                            
                            if hasattr(inline_response, 'response') and inline_response.response:
                                # Extract the response content
                                if hasattr(inline_response.response, 'candidates') and inline_response.response.candidates:
                                    candidate = inline_response.response.candidates[0]
                                    if hasattr(candidate, 'content') and candidate.content:
                                        if hasattr(candidate.content, 'parts') and candidate.content.parts:
                                            text = candidate.content.parts[0].text
                                            result_entry["response"] = {
                                                "choices": [{
                                                    "message": {
                                                        "content": text
                                                    }
                                                }]
                                            }
                                elif hasattr(inline_response.response, 'text'):
                                    # Simpler text response
                                    result_entry["response"] = {
                                        "choices": [{
                                            "message": {
                                                "content": inline_response.response.text
                                            }
                                        }]
                                    }
                            
                            if hasattr(inline_response, 'error') and inline_response.error:
                                result_entry["error"] = str(inline_response.error)
                            
                            f.write(json.dumps(result_entry) + '\n')
                    
                    logger.info(f"Inline results saved to: {results_path}")
                
                else:
                    raise Exception("No results found in batch job (neither file nor inline)")
            
            else:
                raise Exception("No destination found in batch job")
            
            # Create summary
            result_info = {
                "batch_job_name": batch_job_name,
                "display_name": batch_job.display_name,
                "results_file": str(results_path),
                "download_time": time.time(),
                "state": batch_job.state.name
            }
            
            # Save download info
            info_path = results_path.with_suffix('.info.json')
            with open(info_path, 'w') as f:
                json.dump(result_info, f, indent=2)
            
            logger.info("=" * 60)
            logger.info("DOWNLOAD SUCCESSFUL")
            logger.info("=" * 60)
            logger.info(f"Results File: {results_path}")
            logger.info(f"Info File: {info_path}")
            logger.info(f"Batch Job: {batch_job_name}")
            
            return result_info
            
        except Exception as e:
            logger.error(f"Download failed: {e}")
            raise
    
    def process_results(self, results_file_path: str) -> Dict[str, Any]:
        """
        Process downloaded results and extract structured data
        
        Args:
            results_file_path: Path to the downloaded results JSONL file
            
        Returns:
            Dictionary with processing statistics
        """
        logger.info(f"Processing results from: {results_file_path}")
        
        success_count = 0
        error_count = 0
        extracted_data = []
        
        with open(results_file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    result = json.loads(line)
                    
                    if result.get('error'):
                        error_count += 1
                        logger.warning(f"Line {line_num}: Request failed - {result['error']}")
                        continue
                    
                    if result.get('response'):
                        success_count += 1
                        
                        # Extract the text content from Gemini response format
                        response_content = None
                        response = result['response']
                        
                        if 'candidates' in response and response['candidates']:
                            candidate = response['candidates'][0]
                            if 'content' in candidate and 'parts' in candidate['content']:
                                parts = candidate['content']['parts']
                                if parts and 'text' in parts[0]:
                                    response_content = parts[0]['text']
                        
                        if response_content:
                            # Try to extract structured data using config or fallback patterns
                            extracted = self._extract_structured_response(response_content, self.extraction_config)
                            if extracted:
                                # Always a list now
                                for idx, item in enumerate(extracted):
                                    # Create compound row_id for multiple items
                                    base_id = result.get('key')
                                    item['row_id'] = f"{base_id}_{idx:03d}" if len(extracted) > 1 else base_id
                                    extracted_data.append(item)
                        else:
                            # Log cases where there's no text content
                            finish_reason = None
                            if 'candidates' in response and response['candidates']:
                                finish_reason = response['candidates'][0].get('finishReason')
                            logger.warning(f"No text content in response (finish_reason: {finish_reason})")
                
                except json.JSONDecodeError as e:
                    logger.error(f"Line {line_num}: Invalid JSON - {e}")
                    error_count += 1
        
        # Save extracted data
        if extracted_data:
            extracted_path = Path(results_file_path).with_suffix('.extracted.jsonl')
            with open(extracted_path, 'w', encoding='utf-8') as f:
                for item in extracted_data:
                    f.write(json.dumps(item) + '\n')
            
            logger.info(f"Extracted structured data saved to: {extracted_path}")
        
        stats = {
            "total_responses": success_count + error_count,
            "successful_responses": success_count,
            "failed_responses": error_count,
            "extracted_items": len(extracted_data)
        }
        
        logger.info("=" * 40)
        logger.info("PROCESSING SUMMARY")
        logger.info("=" * 40)
        logger.info(f"Total responses: {stats['total_responses']}")
        logger.info(f"Successful: {stats['successful_responses']}")
        logger.info(f"Failed: {stats['failed_responses']}")
        logger.info(f"Extracted structured items: {stats['extracted_items']}")
        
        return stats
    
    def _extract_structured_response(self, content: str, config: Optional[Dict] = None) -> Optional[Dict[str, str]]:
        """Extract structured data from response content using config patterns"""
        import re
        
        if not config or 'patterns' not in config:
            raise ValueError("Extraction config with 'patterns' is required. Use --extraction-config parameter.")
        
        # Use dynamic patterns from config
        result = {"raw_response": content}
        for field, pattern in config['patterns'].items():
            match = re.search(pattern, content, re.DOTALL)
            if match:
                result[field] = match.group(1).strip()
            else:
                result[field] = config.get('defaults', {}).get(field)
        return result


class VertexAIResultsDownloader:
    """Download and process batch results from Vertex AI"""
    
    def __init__(self, project_id: str, location: str = "us-central1", extraction_config: Optional[str] = None):
        """
        Initialize the Vertex AI results downloader
        
        Args:
            project_id: GCP project ID
            location: GCP location
            extraction_config: Path to YAML config file for extraction patterns
        """
        if not VERTEX_AI_AVAILABLE:
            raise ImportError("Vertex AI packages not available. Install with: pip install google-cloud-storage")
        
        self.project_id = project_id
        self.location = location
        
        # Initialize Vertex AI client using Google Gen AI SDK
        from google.genai.types import HttpOptions
        self.client = genai.Client(
            vertexai=True,
            project=project_id,
            location=location,
            http_options=HttpOptions(api_version="v1")
        )
        
        # Initialize GCS client
        self.storage_client = storage.Client(project=project_id)
        
        # Load extraction config if provided
        self.extraction_config = None
        if extraction_config:
            import yaml
            with open(extraction_config, 'r') as f:
                self.extraction_config = yaml.safe_load(f)
            logger.info(f"Loaded extraction config from: {extraction_config}")
        
        logger.info(f"Initialized Vertex AI results downloader for project {project_id} in {location}")
    
    def download_batch_results(self, batch_job_name: str, output_dir: str = "outputs") -> Dict[str, Any]:
        """
        Download results from a completed Vertex AI batch job
        
        Args:
            batch_job_name: Name of the completed batch job
            output_dir: Directory to save results
            
        Returns:
            Dictionary with download information
        """
        logger.info(f"Downloading Vertex AI batch results for job: {batch_job_name}")
        
        try:
            # Get batch job status
            job = self.client.batches.get(name=batch_job_name)
            
            logger.info(f"Batch Job: {job.name}")
            logger.info(f"State: {job.state}")
            
            if job.state != "JOB_STATE_SUCCEEDED":
                raise Exception(f"Batch job not completed successfully. State: {job.state}")
            
            # Create output directory
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Extract job ID from full name
            job_id = batch_job_name.split('/')[-1]
            timestamp = int(time.time())
            results_filename = f"vertex_batch_results_{job_id}_{timestamp}.jsonl"
            results_path = output_path / results_filename
            
            # Debug: Print job attributes
            logger.info(f"Job attributes: {[attr for attr in dir(job) if not attr.startswith('_')]}")
            
            # Get the output GCS location from job
            # In Vertex AI, results are written to GCS output location
            gcs_output_prefix = None
            
            if hasattr(job, 'dest') and job.dest:
                # job.dest is a BatchJobDestination object
                if hasattr(job.dest, 'gcs_uri') and job.dest.gcs_uri:
                    gcs_output_prefix = job.dest.gcs_uri
                    logger.info(f"Results location from job.dest.gcs_uri: {gcs_output_prefix}")
                else:
                    logger.info(f"job.dest object: {job.dest}")
                    gcs_output_prefix = None
            elif hasattr(job, 'config') and hasattr(job.config, 'dest'):
                gcs_output_prefix = job.config.dest
                logger.info(f"Results location from job.config.dest: {gcs_output_prefix}")
            elif hasattr(job, 'output_info'):
                # Alternative location for output
                logger.info(f"Found output_info: {job.output_info}")
                if hasattr(job.output_info, 'gcs_output_directory'):
                    gcs_output_prefix = job.output_info.gcs_output_directory
                    logger.info(f"Results location from output_info: {gcs_output_prefix}")
                else:
                    logger.info("No gcs_output_directory in output_info")
            else:
                logger.info("No dest attribute found")
            
            if gcs_output_prefix:
                
                # List all result files in the output location
                result_files = self._list_gcs_files(gcs_output_prefix)
                
                if not result_files:
                    raise Exception(f"No result files found at {gcs_output_prefix}")
                
                # Download and combine all result files
                all_results = []
                for gcs_file_path in result_files:
                    logger.info(f"Downloading: {gcs_file_path}")
                    file_content = self._download_gcs_file(gcs_file_path)
                    
                    # Parse JSONL content
                    for line in file_content.strip().split('\n'):
                        if line.strip():
                            try:
                                result_data = json.loads(line)
                                all_results.append(result_data)
                            except json.JSONDecodeError as e:
                                logger.warning(f"Failed to parse line: {e}")
                
                # Save combined results
                with open(results_path, 'w', encoding='utf-8') as f:
                    for result in all_results:
                        f.write(json.dumps(result) + '\n')
                
                logger.info(f"Downloaded {len(all_results)} results to: {results_path}")
                
                # Process results if extraction config is provided
                extracted_path = None
                if self.extraction_config:
                    extracted_filename = f"vertex_batch_results_{job_id}_{timestamp}.extracted.jsonl"
                    extracted_path = output_path / extracted_filename
                    self._process_results(results_path, extracted_path)
                
                return {
                    "job_name": batch_job_name,
                    "state": job.state,
                    "results_file": str(results_path),
                    "extracted_file": str(extracted_path) if extracted_path else None,
                    "total_results": len(all_results),
                    "download_timestamp": timestamp
                }
            else:
                raise Exception("Could not determine results location from batch job. Check that the job completed successfully and has output data.")
                
        except Exception as e:
            logger.error(f"Failed to download Vertex AI batch results: {e}")
            raise
    
    def _list_gcs_files(self, gcs_path: str) -> List[str]:
        """List all files in a GCS path"""
        if not gcs_path.startswith('gs://'):
            raise ValueError(f"Invalid GCS path: {gcs_path}")
        
        # Parse GCS path
        path_parts = gcs_path[5:].split('/', 1)  # Remove 'gs://'
        bucket_name = path_parts[0]
        prefix = path_parts[1] if len(path_parts) > 1 else ""
        
        bucket = self.storage_client.bucket(bucket_name)
        blobs = bucket.list_blobs(prefix=prefix)
        
        result_files = []
        for blob in blobs:
            if blob.name.endswith('.jsonl'):
                result_files.append(f"gs://{bucket_name}/{blob.name}")
        
        return result_files
    
    def _download_gcs_file(self, gcs_path: str) -> str:
        """Download content from a GCS file"""
        if not gcs_path.startswith('gs://'):
            raise ValueError(f"Invalid GCS path: {gcs_path}")
        
        # Parse GCS path
        path_parts = gcs_path[5:].split('/', 1)  # Remove 'gs://'
        bucket_name = path_parts[0]
        blob_name = path_parts[1]
        
        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_name)
        
        return blob.download_as_text(encoding='utf-8')
    
    def _process_results(self, input_path: str, output_path: str):
        """Process results using extraction config"""
        if not self.extraction_config or 'patterns' not in self.extraction_config:
            logger.warning("No extraction config provided, skipping processing")
            return
        
        logger.info("Processing results with extraction config...")
        
        processed_results = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    result = json.loads(line)
                    
                    # Extract response content
                    response_text = ""
                    if 'response' in result and 'candidates' in result['response']:
                        for candidate in result['response']['candidates']:
                            if 'content' in candidate and 'parts' in candidate['content']:
                                for part in candidate['content']['parts']:
                                    if 'text' in part:
                                        response_text += part['text']
                    
                    # Apply extraction patterns
                    if response_text:
                        extracted_items = self._extract_structured_response(response_text, self.extraction_config)
                        if extracted_items:
                            # Always a list now (both single and list extraction modes)
                            for idx, item in enumerate(extracted_items):
                                # Create compound row_id for list extraction mode
                                # e.g., chunk_00000001 -> chunk_00000001_000, chunk_00000001_001
                                # This enables tracking through multi-round processing
                                base_id = result.get('custom_id')  # From API response
                                item['row_id'] = f"{base_id}_{idx:03d}" if len(extracted_items) > 1 else base_id
                                # Add metadata
                                item['_metadata'] = {
                                    'row_id': item['row_id'],
                                    'line_number': line_num
                                }
                                processed_results.append(item)
                    
                except json.JSONDecodeError as e:
                    logger.warning(f"Line {line_num}: Invalid JSON - {e}")
                except Exception as e:
                    logger.warning(f"Line {line_num}: Processing error - {e}")
        
        # Save processed results
        with open(output_path, 'w', encoding='utf-8') as f:
            for result in processed_results:
                f.write(json.dumps(result) + '\n')
        
        logger.info(f"Processed {len(processed_results)} results to: {output_path}")
    
    def _extract_structured_response(self, content: str, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Extract structured data from response content using regex patterns.
        
        Supports two extraction modes:
        1. Single mode (default): Extract one set of fields, return as list with one item
        2. List mode: Extract multiple items using delimiter pattern, return as list
        
        Always returns a list for consistency across both modes.
        
        Args:
            content: Raw text response from the model
            config: Extraction configuration with patterns and optional list mode settings
            
        Returns:
            List of extracted dictionaries (even for single mode)
            Returns empty list if no matches found
        """
        import re
        
        if not config or 'patterns' not in config:
            return None
        
        extraction_mode = config.get('extraction_mode', 'single')
        patterns = config['patterns']
        defaults = config.get('defaults', {})
        
        if extraction_mode == 'list':
            # Extract multiple items using delimiter pattern
            item_pattern = config.get('item_pattern', r'<ITEM>(.*?)</ITEM>')
            items = []
            
            # Find all item blocks
            item_blocks = re.findall(item_pattern, content, re.DOTALL)
            
            for block in item_blocks:
                result = {}
                for field, pattern in patterns.items():
                    match = re.search(pattern, block, re.DOTALL)
                    if match:
                        result[field] = match.group(1).strip()
                    else:
                        result[field] = defaults.get(field)
                items.append(result)
            
            # Return list of items (empty list if no items found)
            return items if items else []
        else:
            # Single item extraction - also return as list for consistency
            result = {}
            for field, pattern in patterns.items():
                match = re.search(pattern, content, re.DOTALL)
                if match:
                    result[field] = match.group(1).strip()
                else:
                    result[field] = defaults.get(field)
            # Always return list for simplicity
            return [result]


def auto_detect_output_dir(batch_job_name: str, config_path: str) -> str:
    """
    Auto-detect the output directory based on vertex batch job files.
    
    Args:
        batch_job_name: The batch job name/ID
        config_path: Path to config file (e.g., config_mcq.yaml)
    
    Returns:
        Detected output directory (e.g., 'outputs/mcq') or default 'outputs'
    """
    # Extract config name for directory detection
    config_name = Path(config_path).stem
    if config_name.startswith('config_'):
        config_name = config_name[7:]  # Remove "config_" prefix
    
    expected_config_dir = Path(f"outputs/{config_name}")
    
    # Look for vertex batch job files in the config directory
    if expected_config_dir.exists():
        job_files = list(expected_config_dir.glob("vertex_batch_job_*.json"))
        
        # Check if any job file contains our batch job name
        for job_file in job_files:
            try:
                with open(job_file, 'r') as f:
                    job_data = json.load(f)
                    if batch_job_name in job_data.get('job_name', ''):
                        logger.info(f"✅ Auto-detected output directory: {expected_config_dir}")
                        return str(expected_config_dir)
            except:
                continue
    
    # Fallback: check if config-based directory exists and has recent job files
    if expected_config_dir.exists():
        recent_job_files = [f for f in expected_config_dir.glob("vertex_batch_job_*.json") if f.stat().st_mtime > time.time() - 86400]  # Within 24 hours
        if recent_job_files:
            logger.info(f"📁 Using config-based directory (found recent job files): {expected_config_dir}")
            return str(expected_config_dir)
    
    # Default fallback
    logger.info(f"⚠️  Using default directory: outputs")
    return "outputs"


def main():
    """Main function"""
    import argparse
    from utils.config import load_config
    
    parser = argparse.ArgumentParser(description='Download batch results from Gemini API (Direct or Vertex AI)')
    parser.add_argument('batch_job_name', help='Name of the completed batch job')
    parser.add_argument('--output-dir', default='outputs', help='Directory to save results')
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file to use (default: config.yaml)')
    parser.add_argument('--api-key', type=str, help='Gemini API key (for Direct API only)')
    parser.add_argument('--process', action='store_true', help='Process results after downloading')
    parser.add_argument('--extraction-config', type=str, required=True, help='YAML config file for extraction patterns (required)')
    
    # Vertex AI specific options (can override config)
    parser.add_argument('--project-id', type=str, help='GCP project ID (for Vertex AI)')
    parser.add_argument('--location', type=str, help='GCP location (for Vertex AI)')
    
    args = parser.parse_args()
    
    # Load configuration from specified config file
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    api_type = config.get('api_type', 'direct')
    project_id = args.project_id
    location = args.location
    
    # Extract Vertex AI config if present
    if api_type == 'vertex' and 'vertex_config' in config:
        vertex_config = config['vertex_config']
        project_id = project_id or vertex_config.get('project_id')
        location = location or vertex_config.get('location', 'us-central1')
    
    logger.info(f"Using API type: {api_type}")
    
    # Auto-detect API type from batch job name if not vertex from config
    if api_type != 'vertex':
        if 'projects/' in args.batch_job_name and 'batchPredictionJobs/' in args.batch_job_name:
            api_type = 'vertex'
            logger.info("Detected Vertex AI batch job format")
        else:
            logger.info("Using Direct Gemini API batch job format")
    
    try:
        # Initialize appropriate downloader based on API type
        if api_type == 'vertex':
            if not project_id:
                logger.error("Vertex AI requires project_id. Provide via --project-id or config file.")
                return 1
            
            downloader = VertexAIResultsDownloader(
                project_id=project_id,
                location=location,
                extraction_config=args.extraction_config
            )
        else:
            downloader = DirectGeminiResultsDownloader(
                api_key=args.api_key,
                extraction_config=args.extraction_config
            )
        
        # Auto-detect output directory if using default
        output_dir = args.output_dir
        if args.output_dir == 'outputs':  # Only auto-detect if using default
            output_dir = auto_detect_output_dir(args.batch_job_name, args.config)
        
        # Download results
        result_info = downloader.download_batch_results(args.batch_job_name, output_dir)
        
        logger.info("="*60)
        logger.info("DOWNLOAD SUCCESSFUL")
        logger.info("="*60)
        logger.info(f"Results file: {result_info['results_file']}")
        if result_info.get('extracted_file'):
            logger.info(f"Extracted file: {result_info['extracted_file']}")
        logger.info(f"Total results: {result_info.get('total_results', 'unknown')}")
        
        return 0
    
    except KeyboardInterrupt:
        logger.info("Download cancelled by user")
        return 1
    except Exception as e:
        logger.error(f"Download failed: {e}")
        import traceback
        logger.error("Traceback:")
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    exit(main())