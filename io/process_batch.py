#!/usr/bin/env python3
"""
UNIFIED BATCH PROCESSOR: Process Single or Multiple Batch Files

PIPELINE POSITION: Unified entry point for all batch processing
- Input: Single JSONL file OR multiple part files
- Output: Processed results with structured extraction

WHAT IT DOES:
1. Auto-detects single batch vs multi-part scenario
2. Uploads batch file(s) to Gemini API
3. Submits job(s) and waits for completion
4. Downloads results with configurable extraction
5. Combines results if multiple parts

UNIFIED APPROACH:
- Single batch: Just one iteration of the multi-part logic
- Multi-part: Full sequential processing with resume capability
- Same interface and output format for both

USE CASES:
- Process single batch: validation_pipeline_demo.jsonl
- Process multi-part: gemini_requests_part_*.jsonl
- Resume interrupted multi-part processing
- Automatic extraction with configurable patterns

EXAMPLE WORKFLOWS:

# Process single batch file
python io/process_batch.py outputs/validation_pipeline_demo.jsonl --extraction-config extraction_configs/instruction_answer.yaml

# Process multiple parts
python io/process_batch.py --batch-dir outputs --pattern "gemini_requests_part_*.jsonl" --extraction-config extraction_configs/instruction_answer.yaml

# Resume from specific part
python io/process_batch.py --batch-dir outputs --pattern "*_part_*.jsonl" --start-from 3 --extraction-config extraction_configs/grounding_evaluation.yaml

OUTPUT:
- Raw API response files
- Extracted structured data files  
- Combined final results (for multi-part)
- Processing logs and statistics
"""

import os
import sys
import glob
import time
import json
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from google import genai
except ImportError:
    print("Error: google-genai package not installed")
    print("Install with: pip install google-genai")
    sys.exit(1)

# Try to load .env file if it exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class UnifiedBatchProcessor:
    """Unified processor for single or multiple batch files with extraction"""
    
    def __init__(self, api_key: Optional[str] = None, wait_interval: int = 120, model_name: str = "gemini-2.5-flash-lite", 
                 api_type: str = "vertex", project_id: Optional[str] = None, location: str = "us-central1", 
                 bucket_name: Optional[str] = None):
        """
        Initialize unified batch processor
        
        Args:
            api_key: Gemini API key (or use GEMINI_API_KEY env var) - only for Direct API
            wait_interval: Seconds to wait between status checks (default: 120)
            model_name: Model to use for batch jobs (default: gemini-2.5-flash-lite)
            api_type: "direct" for Direct Gemini API or "vertex" for Vertex AI (default: vertex)
            project_id: GCP project ID (required for Vertex AI)
            location: GCP location (default: us-central1)
            bucket_name: GCS bucket name (for Vertex AI)
        """
        self.api_type = api_type
        self.wait_interval = wait_interval
        self.model_name = model_name
        self.project_id = project_id
        self.location = location
        self.bucket_name = bucket_name
        
        if api_type == "direct":
            # Direct Gemini API setup
            self.api_key = api_key or os.getenv('GEMINI_API_KEY')
            if not self.api_key:
                raise ValueError("API key required for Direct API. Set GEMINI_API_KEY environment variable or pass api_key parameter")
            self.client = genai.Client(api_key=self.api_key)
        else:
            # Vertex AI setup - no API key needed, uses gcloud auth
            if not project_id:
                raise ValueError("project_id required for Vertex AI mode")
            # Vertex AI client will be created by the uploader
            
        logger.info(f"Initialized Unified Batch Processor (API: {api_type}, wait interval: {wait_interval}s, model: {model_name})")
    
    def process_single_batch(self, file_path: str, extraction_config: str, output_dir: str = "outputs") -> Dict[str, Any]:
        """
        Process a single batch file - simplified case of multi-part processing
        
        Args:
            file_path: Path to single JSONL batch file
            extraction_config: Path to extraction config YAML
            output_dir: Directory for output files
            
        Returns:
            Processing results with file paths and statistics
        """
        logger.info(f"Processing single batch file: {file_path}")
        
        # Single file is just a list with one item
        batch_files = [file_path]
        return self.process_batch_files(batch_files, extraction_config, output_dir, start_from=0)
    
    def process_multiple_batches(self, batch_dir: str, pattern: str, extraction_config: str, 
                               output_dir: str = "outputs", start_from: int = 0) -> Dict[str, Any]:
        """
        Process multiple batch part files sequentially
        
        Args:
            batch_dir: Directory containing batch part files
            pattern: Glob pattern for batch files (e.g., "*_part_*.jsonl")
            extraction_config: Path to extraction config YAML
            output_dir: Directory for output files  
            start_from: Part number to resume from (default: 0)
            
        Returns:
            Processing results with file paths and statistics
        """
        # Find all part files
        batch_files = self.find_part_files(batch_dir, pattern)
        
        if not batch_files:
            raise ValueError(f"No batch files found matching pattern '{pattern}' in directory '{batch_dir}'")
        
        logger.info(f"Found {len(batch_files)} batch files matching pattern: {pattern}")
        return self.process_batch_files(batch_files, extraction_config, output_dir, start_from)
    
    def process_batch_files(self, batch_files: List[str], extraction_config: str, 
                          output_dir: str = "outputs", start_from: int = 0) -> Dict[str, Any]:
        """
        Core processing logic for single or multiple batch files
        
        Args:
            batch_files: List of batch file paths (can be single file)
            extraction_config: Path to extraction config YAML
            output_dir: Directory for output files
            start_from: File index to resume from
            
        Returns:
            Processing results with file paths and statistics
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        total_files = len(batch_files)
        processed_results = []
        failed_files = []
        
        logger.info(f"Starting batch processing: {total_files} files, starting from index {start_from}")
        
        for i, batch_file in enumerate(batch_files):
            if i < start_from:
                logger.info(f"Skipping file {i}: {batch_file} (resume from {start_from})")
                continue
                
            logger.info(f"Processing file {i+1}/{total_files}: {batch_file}")
            
            try:
                # Step 1: Upload batch file
                logger.info(f"Uploading batch file: {batch_file}")
                upload_result = self._upload_batch_file(batch_file)
                # Handle different job name keys for different API types
                job_name = upload_result.get('name') or upload_result.get('batch_job_name')
                
                if not job_name:
                    raise ValueError("No job name returned from upload")
                
                logger.info(f"Batch job created: {job_name}")
                
                # Step 2: Wait for completion
                logger.info(f"Waiting for job completion...")
                final_status = self._wait_for_completion(job_name)
                
                if final_status != 'succeeded':
                    raise ValueError(f"Job failed with status: {final_status}")
                
                # Step 3: Download and extract results
                logger.info(f"Downloading and extracting results...")
                result_files = self._download_and_extract(job_name, extraction_config, output_path)
                
                processed_results.append({
                    'file_index': i,
                    'batch_file': batch_file,
                    'job_name': job_name,
                    'status': 'completed',
                    'result_files': result_files
                })
                
                logger.info(f"✅ Successfully processed file {i+1}/{total_files}")
                
            except Exception as e:
                logger.error(f"❌ Failed to process file {i+1}/{total_files}: {batch_file}")
                logger.error(f"Error: {e}")
                failed_files.append({
                    'file_index': i,
                    'batch_file': batch_file,
                    'error': str(e)
                })
                continue
        
        # Step 4: Combine results if multiple files
        combined_file = None
        if len(batch_files) > 1:
            combined_file = self._combine_results(processed_results, output_path)
        
        # Generate summary
        summary = {
            'total_files': total_files,
            'processed_files': len(processed_results),
            'failed_files': len(failed_files),
            'success_rate': len(processed_results) / total_files * 100,
            'processed_results': processed_results,
            'failed_files': failed_files,
            'combined_results_file': combined_file
        }
        
        logger.info(f"🎉 Batch processing complete!")
        logger.info(f"📊 Success rate: {summary['success_rate']:.1f}% ({summary['processed_files']}/{summary['total_files']})")
        
        if combined_file:
            logger.info(f"📁 Combined results: {combined_file}")
        
        return summary
    
    def find_part_files(self, part_dir: str, pattern: str) -> List[str]:
        """Find and sort part files matching pattern"""
        search_pattern = os.path.join(part_dir, pattern)
        files = glob.glob(search_pattern)
        
        # Sort files naturally (part_000, part_001, etc.)
        files.sort()
        return files
    
    def _upload_batch_file(self, file_path: str) -> Dict[str, Any]:
        """Upload single batch file and create job"""
        # Import upload functionality from existing uploader
        import os
        io_dir = os.path.dirname(__file__)
        sys.path.append(io_dir)
        
        if self.api_type == "direct":
            from upload_api_batch import DirectGeminiUploader
            uploader = DirectGeminiUploader(self.api_key)
        else:
            from upload_api_batch import VertexAIBatchUploader
            uploader = VertexAIBatchUploader(
                project_id=self.project_id,
                location=self.location,
                bucket_name=self.bucket_name
            )
        
        return uploader.upload_batch_file(file_path, model_name=self.model_name)
    
    def _wait_for_completion(self, job_name: str) -> str:
        """Wait for batch job completion"""
        logger.info(f"Monitoring job: {job_name}")
        
        while True:
            try:
                # Get job status based on API type
                if self.api_type == "direct":
                    response = self.client.batches.get(job_name)
                    status = response.state.name.lower()
                else:
                    # For Vertex AI, use the uploader's check method
                    io_dir = os.path.dirname(__file__)
                    sys.path.append(io_dir)
                    from upload_api_batch import VertexAIBatchUploader
                    uploader = VertexAIBatchUploader(
                        project_id=self.project_id,
                        location=self.location,
                        bucket_name=self.bucket_name
                    )
                    status_info = uploader.check_batch_status(job_name)
                    status = status_info['state'].lower()
                
                logger.info(f"Job status: {status}")
                
                if status in ['succeeded', 'job_state_succeeded']:
                    logger.info("🎉 Job completed successfully!")
                    return 'succeeded'
                elif status in ['failed', 'cancelled', 'job_state_failed', 'job_state_cancelled']:
                    logger.error(f"❌ Job failed with status: {status}")
                    return status
                elif status in ['queued', 'running', 'job_state_queued', 'job_state_running', 'job_state_pending']:
                    logger.info(f"⏳ Job still {status}, waiting {self.wait_interval}s...")
                    time.sleep(self.wait_interval)
                else:
                    logger.warning(f"Unknown status: {status}, continuing to wait...")
                    time.sleep(self.wait_interval)
                    
            except Exception as e:
                logger.error(f"Error checking job status: {e}")
                time.sleep(self.wait_interval)
    
    def _download_and_extract(self, job_name: str, extraction_config: str, output_path: Path) -> Dict[str, str]:
        """Download and extract results using existing downloader"""
        import os
        io_dir = os.path.dirname(__file__)
        sys.path.append(io_dir)
        
        # Use appropriate downloader based on API type
        if self.api_type == "direct":
            from download_extract_results import DirectGeminiDownloader
            downloader = DirectGeminiDownloader(self.api_key, extraction_config)
        else:
            # For Vertex AI, we'll need to create a Vertex AI downloader
            # For now, let's use the Direct downloader but modify it for Vertex AI results
            from download_extract_results import DirectGeminiDownloader
            downloader = DirectGeminiDownloader(None, extraction_config)  # No API key needed for Vertex AI
        
        # Download and process results
        return downloader.download_and_process_results(job_name, str(output_path))
    
    def _combine_results(self, processed_results: List[Dict], output_path: Path) -> str:
        """Combine multiple result files into single dataset"""
        logger.info("Combining results from multiple parts...")
        
        all_extracted_data = []
        
        for result in processed_results:
            result_files = result.get('result_files', {})
            extracted_file = result_files.get('extracted_file')
            
            if extracted_file and os.path.exists(extracted_file):
                logger.info(f"Reading extracted data from: {extracted_file}")
                
                with open(extracted_file, 'r') as f:
                    for line in f:
                        if line.strip():
                            data = json.loads(line)
                            all_extracted_data.append(data)
        
        # Save combined results
        combined_file = output_path / "combined_batch_results.extracted.jsonl"
        
        with open(combined_file, 'w') as f:
            for item in all_extracted_data:
                f.write(json.dumps(item) + '\n')
        
        logger.info(f"📁 Combined {len(all_extracted_data)} results into: {combined_file}")
        return str(combined_file)


def main():
    parser = argparse.ArgumentParser(description='Unified Batch Processor - Handle single or multiple batch files')
    
    # Single file mode
    parser.add_argument('file_path', nargs='?', help='Path to single JSONL batch file (for single file mode)')
    
    # Multi-file mode  
    parser.add_argument('--batch-dir', type=str, help='Directory containing batch part files (for multi-part mode)')
    parser.add_argument('--pattern', type=str, help='Glob pattern for batch files (e.g., "*_part_*.jsonl")')
    parser.add_argument('--start-from', type=int, default=0, help='Part number to resume from (default: 0)')
    
    # Common options
    parser.add_argument('--extraction-config', type=str, required=True, help='YAML config file for extraction patterns (required)')
    parser.add_argument('--output-dir', type=str, default='outputs', help='Output directory (default: outputs)')
    parser.add_argument('--wait-interval', type=int, default=120, help='Seconds between status checks (default: 120)')
    parser.add_argument('--model-name', type=str, default='gemini-2.5-flash-lite', help='Model name (default: gemini-2.5-flash-lite)')
    parser.add_argument('--api-key', type=str, help='Gemini API key (or use GEMINI_API_KEY env var)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.file_path and (args.batch_dir or args.pattern):
        parser.error("Cannot specify both single file and multi-part options")
    
    if not args.file_path and not (args.batch_dir and args.pattern):
        parser.error("Must specify either single file path OR both --batch-dir and --pattern")
    
    try:
        # Load config to determine API type and settings
        import sys
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from utils.config import load_config
        config = load_config()
        
        api_type = config.get('api_type', 'vertex')  # Default to Vertex AI
        
        # Initialize processor based on API type
        if api_type == "vertex":
            vertex_config = config.get('vertex_config', {})
            processor = UnifiedBatchProcessor(
                api_key=args.api_key,  # Not used for Vertex AI
                wait_interval=args.wait_interval,
                model_name=args.model_name,
                api_type=api_type,
                project_id=vertex_config.get('project_id'),
                location=vertex_config.get('location', 'us-central1'),
                bucket_name=vertex_config.get('bucket_name')
            )
        else:
            processor = UnifiedBatchProcessor(
                api_key=args.api_key,
                wait_interval=args.wait_interval,
                model_name=args.model_name,
                api_type=api_type
            )
        
        # Process based on mode
        if args.file_path:
            # Single file mode
            logger.info("🔄 Single batch mode")
            results = processor.process_single_batch(
                args.file_path,
                args.extraction_config,
                args.output_dir
            )
        else:
            # Multi-part mode
            logger.info("🔄 Multi-part batch mode")
            results = processor.process_multiple_batches(
                args.batch_dir,
                args.pattern,
                args.extraction_config,
                args.output_dir,
                args.start_from
            )
        
        # Print summary
        print("\n" + "="*60)
        print("📊 PROCESSING SUMMARY")
        print("="*60)
        print(f"Total files: {results['total_files']}")
        print(f"Processed: {results['processed_files']}")
        print(f"Failed: {results['failed_files']}")
        print(f"Success rate: {results['success_rate']:.1f}%")
        
        if results['combined_results_file']:
            print(f"Combined results: {results['combined_results_file']}")
        
        return 0 if results['failed_files'] == 0 else 1
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())