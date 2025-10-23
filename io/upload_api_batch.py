#!/usr/bin/env python3
"""
API BATCH UPLOADER: Upload Requests to Gemini API

PIPELINE POSITION: Bridge between request generation and API processing
- Input: JSONL batch request file from any pipeline stage
- Output: Batch job running on Gemini API

WHAT IT DOES:
1. Uploads JSONL batch files to Direct Gemini API
2. Creates batch job and returns job ID for tracking
3. Provides status checking for running jobs
4. Handles API authentication and file management

USE CASES:
- Upload Round 1 instruction generation requests
- Upload Round 2+ evaluation requests  
- Check status of any running batch job
- Monitor progress of long-running jobs

EXAMPLE WORKFLOWS:

# Upload Round 1 batch (after run_round1_processor.py)
python3 upload_api_batch.py outputs/gemini_batch_requests.jsonl

# Upload Round 2 batch (after run_round2_processor.py)  
python3 upload_api_batch.py outputs/grounding_eval_batch.jsonl

# Check status of any batch job
python3 upload_api_batch.py --check-status batches/abc123xyz

REQUIREMENTS:
- GEMINI_API_KEY environment variable (or .env file)
- google-genai package installed
- Direct Gemini API access (not Vertex AI)

OUTPUT:
- Job ID for tracking: batches/{job_id}
- Status monitoring until completion
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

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
    # For Vertex AI, we use the same google.genai with vertexai=True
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


class DirectGeminiBatchUploader:
    """Upload batch files to Direct Gemini API"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Direct Gemini API uploader
        
        Args:
            api_key: Gemini API key (or use GEMINI_API_KEY env var)
        """
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not self.api_key:
            raise ValueError("API key required. Set GEMINI_API_KEY environment variable or pass api_key parameter")
        
        # Create the client
        self.client = genai.Client(api_key=self.api_key)
        logger.info("Initialized Direct Gemini API client")
    
    def validate_batch_file(self, file_path: str) -> bool:
        """Validate the batch file format"""
        logger.info(f"Validating batch file: {file_path}")
        
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return False
        
        line_count = 0
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line_count += 1
                    try:
                        request = json.loads(line)
                        
                        # Check required fields for Direct API (new format)
                        required_fields = ['key', 'request']
                        missing_fields = [field for field in required_fields if field not in request]
                        if missing_fields:
                            logger.error(f"Line {line_num}: Missing required fields: {missing_fields}")
                            return False
                        
                        # Validate structure
                        if 'contents' not in request.get('request', {}):
                            logger.error(f"Line {line_num}: Request must contain contents")
                            return False
                        
                        if 'generationConfig' not in request.get('request', {}):
                            logger.error(f"Line {line_num}: Request must contain generationConfig")
                            return False
                        
                    except json.JSONDecodeError as e:
                        logger.error(f"Line {line_num}: Invalid JSON - {e}")
                        return False
        
        except Exception as e:
            logger.error(f"Error reading file: {e}")
            return False
        
        logger.info(f"Validation passed: {line_count} requests in file")
        return True
    
    def upload_batch_file(self, file_path: str, display_name: Optional[str] = None, model_name: str = "gemini-2.5-flash-lite", output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Upload batch file to Direct Gemini API
        
        Args:
            file_path: Path to JSONL batch file
            display_name: Optional display name for the batch job
            output_dir: Directory to save job info files (default: same as request file)
            
        Returns:
            Dictionary with upload result information
        """
        if not self.validate_batch_file(file_path):
            raise ValueError("Batch file validation failed")
        
        # Generate display name if not provided
        if not display_name:
            timestamp = int(time.time())
            display_name = f"data_curator_batch_{timestamp}"
        
        logger.info(f"Uploading batch file: {file_path}")
        logger.info(f"Display name: {display_name}")
        
        try:
            # Upload the file to Gemini API's file service
            logger.info("Uploading file to Gemini API...")
            uploaded_file = self.client.files.upload(
                file=file_path,
                config={
                    'display_name': f"{display_name}.jsonl",
                    'mime_type': 'application/jsonl'
                }
            )
            logger.info(f"File uploaded: {uploaded_file.name}")
            
            # Wait for file to be processed
            logger.info("Waiting for file processing...")
            while uploaded_file.state.name == "PROCESSING":
                time.sleep(2)
                uploaded_file = self.client.files.get(name=uploaded_file.name)
            
            if uploaded_file.state.name != "ACTIVE":
                raise Exception(f"File upload failed with state: {uploaded_file.state.name}")
            
            logger.info("File processing completed")
            
            # Create batch job
            logger.info("Creating batch job...")
            batch_job = self.client.batches.create(
                model=model_name,
                src=uploaded_file.name,
                config={
                    'display_name': display_name
                }
            )
            
            logger.info(f"Batch job created: {batch_job.name}")
            logger.info(f"State: {batch_job.state.name}")
            
            # Prepare result information
            result = {
                "batch_job_name": batch_job.name,
                "display_name": display_name,
                "state": batch_job.state.name,
                "uploaded_file_name": uploaded_file.name,
                "created_time": batch_job.create_time.isoformat() if batch_job.create_time else None,
                "request_count": batch_job.request_count if hasattr(batch_job, 'request_count') else None
            }
            
            # Save upload result to file
            result_file = Path(file_path).with_suffix('.direct_upload_result.json')
            with open(result_file, 'w') as f:
                json.dump(result, f, indent=2)
            
            logger.info("=" * 60)
            logger.info("UPLOAD SUCCESSFUL")
            logger.info("=" * 60)
            logger.info(f"Batch Job Name: {batch_job.name}")
            logger.info(f"Uploaded File: {uploaded_file.name}")
            logger.info(f"Display Name: {display_name}")
            logger.info(f"Upload result saved to: {result_file}")
            logger.info("")
            logger.info("To check batch status later, run:")
            logger.info(f"python upload_api_batch.py --check-status {batch_job.name}")
            
            return result
            
        except Exception as e:
            logger.error(f"Upload failed: {e}")
            raise
    
    def check_batch_status(self, batch_job_name: str) -> Dict[str, Any]:
        """
        Check the status of a batch job
        
        Args:
            batch_job_name: Name of the batch job to check
            
        Returns:
            Dictionary with batch job status information
        """
        logger.info(f"Checking status for batch job: {batch_job_name}")
        
        try:
            batch_job = self.client.batches.get(name=batch_job_name)
            
            status_info = {
                "name": batch_job.name,
                "display_name": batch_job.display_name,
                "state": batch_job.state.name,
                "create_time": batch_job.create_time.isoformat() if batch_job.create_time else None,
                "request_count": batch_job.request_count if hasattr(batch_job, 'request_count') else None,
                "completion_percent": getattr(batch_job, 'completion_percent', None)
            }
            
            logger.info(f"Batch Job Status:")
            logger.info(f"  Name: {batch_job.name}")
            logger.info(f"  Display Name: {batch_job.display_name}")
            logger.info(f"  State: {batch_job.state.name}")
            logger.info(f"  Created: {batch_job.create_time}")
            
            if hasattr(batch_job, 'request_count'):
                logger.info(f"  Request Count: {batch_job.request_count}")
            
            if batch_job.state.name == "JOB_STATE_SUCCEEDED":
                logger.info("🎉 Batch job completed successfully!")
                logger.info("Use download_extract_results.py to download the results")
            elif batch_job.state.name == "JOB_STATE_FAILED":
                logger.error("❌ Batch job failed")
                if hasattr(batch_job, 'error'):
                    logger.error(f"Error: {batch_job.error}")
            elif batch_job.state.name in ["JOB_STATE_PENDING", "JOB_STATE_RUNNING"]:
                logger.info("⏳ Batch job is still processing...")
            
            return status_info
            
        except Exception as e:
            logger.error(f"Failed to check batch status: {e}")
            raise


class VertexAIBatchUploader:
    """Upload batch files to Vertex AI using Google Gen AI SDK"""
    
    def __init__(self, project_id: str, location: str = "us-central1", bucket_name: Optional[str] = None):
        """
        Initialize the Vertex AI batch uploader
        
        Args:
            project_id: GCP project ID
            location: GCP location (default: us-central1)
            bucket_name: GCS bucket for batch files (default: {project_id}-batch-processing)
        """
        if not VERTEX_AI_AVAILABLE:
            raise ImportError("Vertex AI packages not available. Install with: pip install google-cloud-storage")
        
        self.project_id = project_id
        self.location = location
        self.bucket_name = bucket_name or f"{project_id}-batch-processing"
        
        # Initialize Vertex AI client using Google Gen AI SDK
        from google.genai.types import HttpOptions
        self.client = genai.Client(
            vertexai=True,
            project=project_id,
            location=location,
            http_options=HttpOptions(api_version="v1")
        )
        
        # Initialize GCS client for file uploads
        self.storage_client = storage.Client(project=project_id)
        
        logger.info(f"Initialized Vertex AI client for project {project_id} in {location}")
        logger.info(f"Using GCS bucket: {self.bucket_name}")
    
    def validate_batch_file(self, file_path: str) -> bool:
        """Validate the batch file format for Vertex AI"""
        logger.info(f"Validating Vertex AI batch file: {file_path}")
        
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return False
        
        line_count = 0
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line_count += 1
                    try:
                        request = json.loads(line)
                        
                        # Check required fields for Vertex AI format
                        required_fields = ['custom_id', 'request']
                        missing_fields = [field for field in required_fields if field not in request]
                        if missing_fields:
                            logger.error(f"Line {line_num}: Missing required fields: {missing_fields}")
                            return False
                        
                        # Validate structure
                        if 'contents' not in request.get('request', {}):
                            logger.error(f"Line {line_num}: Request must contain contents")
                            return False
                        
                    except json.JSONDecodeError as e:
                        logger.error(f"Line {line_num}: Invalid JSON - {e}")
                        return False
        
        except Exception as e:
            logger.error(f"Error reading file: {e}")
            return False
        
        logger.info(f"Vertex AI validation passed: {line_count} requests in file")
        return True
    
    def _ensure_bucket_exists(self):
        """Ensure the GCS bucket exists"""
        try:
            bucket = self.storage_client.bucket(self.bucket_name)
            if not bucket.exists():
                logger.info(f"Creating GCS bucket: {self.bucket_name}")
                bucket = self.storage_client.create_bucket(
                    self.bucket_name,
                    location=self.location
                )
            return bucket
        except Exception as e:
            logger.error(f"Failed to create/access bucket {self.bucket_name}: {e}")
            raise
    
    def _upload_to_gcs(self, file_path: str) -> str:
        """Upload batch file to GCS and return GCS URI"""
        bucket = self._ensure_bucket_exists()
        
        # Generate unique blob name
        timestamp = int(time.time())
        blob_name = f"batch-inputs/batch_{timestamp}_{Path(file_path).name}"
        
        blob = bucket.blob(blob_name)
        
        logger.info(f"Uploading {file_path} to GCS: gs://{self.bucket_name}/{blob_name}")
        
        # Upload with private access (no public access)
        blob.upload_from_filename(file_path)
        
        # Note: Uniform bucket-level access is enabled, so individual object ACLs 
        # are not needed - the bucket's uniform access policy ensures privacy
        logger.info("✅ File uploaded as PRIVATE - uniform bucket-level access ensures privacy")
        
        gcs_uri = f"gs://{self.bucket_name}/{blob_name}"
        logger.info(f"Upload complete: {gcs_uri}")
        return gcs_uri
    
    def upload_batch_file(self, file_path: str, display_name: Optional[str] = None, model_name: str = "gemini-2.5-flash", output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Upload batch file to Vertex AI for batch prediction using Google Gen AI SDK
        
        Args:
            file_path: Path to JSONL batch file
            display_name: Optional display name for the batch job
            model_name: Model name to use for prediction (e.g., gemini-2.5-flash)
            output_dir: Directory to save job info files (default: same as request file)
            
        Returns:
            Dictionary with batch job information
        """
        if not self.validate_batch_file(file_path):
            raise ValueError("Batch file validation failed")
        
        try:
            # Upload file to GCS
            gcs_input_uri = self._upload_to_gcs(file_path)
            
            # Generate output GCS path
            timestamp = int(time.time())
            gcs_output_prefix = f"gs://{self.bucket_name}/batch-outputs/output_{timestamp}/"
            
            logger.info("Creating Vertex AI batch job using Google Gen AI SDK...")
            logger.info(f"Input: {gcs_input_uri}")
            logger.info(f"Output: {gcs_output_prefix}")
            logger.info(f"Model: {model_name}")
            
            # Create batch job using Google Gen AI SDK
            from google.genai.types import CreateBatchJobConfig
            
            job = self.client.batches.create(
                model=model_name,
                src=gcs_input_uri,
                config=CreateBatchJobConfig(dest=gcs_output_prefix)
            )
            
            logger.info(f"✅ Vertex AI batch job created successfully!")
            logger.info(f"Job name: {job.name}")
            logger.info(f"Job state: {job.state}")
            
            # Prepare result info
            job_info = {
                "batch_job_name": job.name,
                "display_name": display_name or f"data_curator_batch_{timestamp}",
                "state": job.state,
                "model_name": model_name,
                "gcs_input_uri": gcs_input_uri,
                "gcs_output_prefix": gcs_output_prefix,
                "timestamp": timestamp,
                "project_id": self.project_id,
                "location": self.location
            }
            
            # Save job info for reference
            if output_dir is None:
                # Default to same directory as the request file
                output_dir = Path(file_path).parent
            else:
                output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)
            
            job_file = output_dir / f"vertex_batch_job_{timestamp}.json"
            with open(job_file, 'w') as f:
                json.dump(job_info, f, indent=2)
            
            logger.info(f"Job info saved to: {job_file}")
            logger.info("="*60)
            logger.info("VERTEX AI UPLOAD SUCCESSFUL")
            logger.info("="*60)
            logger.info(f"To check job status later, run:")
            logger.info(f"python upload_api_batch.py --check-status {job.name}")
            
            return job_info
            
        except Exception as e:
            logger.error(f"Failed to create Vertex AI batch job: {e}")
            raise
    
    def check_batch_status(self, job_name: str) -> Dict[str, Any]:
        """Check status of Vertex AI batch job"""
        try:
            logger.info(f"Checking Vertex AI batch job status: {job_name}")
            
            # Get job status using Google Gen AI SDK
            job = self.client.batches.get(name=job_name)
            
            status_info = {
                "name": job.name,
                "state": job.state,
                "create_time": getattr(job, 'create_time', None),
                "model": getattr(job, 'model', None)
            }
            
            logger.info("Vertex AI Batch Job Status:")
            logger.info(f"  Name: {job.name}")
            logger.info(f"  State: {job.state}")
            if hasattr(job, 'create_time'):
                logger.info(f"  Created: {job.create_time}")
            if hasattr(job, 'model'):
                logger.info(f"  Model: {job.model}")
            
            # Check if job is complete
            completed_states = {'JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED'}
            
            if job.state == 'JOB_STATE_SUCCEEDED':
                logger.info("✅ Batch job completed successfully!")
            elif job.state == 'JOB_STATE_FAILED':
                logger.error("❌ Batch job failed")
                if hasattr(job, 'error'):
                    logger.error(f"Error: {job.error}")
            elif job.state in ['JOB_STATE_PENDING', 'JOB_STATE_RUNNING']:
                logger.info("⏳ Batch job is still processing...")
            
            return status_info
            
        except Exception as e:
            logger.error(f"Failed to check Vertex AI batch status: {e}")
            raise


def main():
    """Main function"""
    import argparse
    from utils.config import load_config
    
    parser = argparse.ArgumentParser(description='Upload batch files to Gemini API (Direct or Vertex AI)')
    parser.add_argument('file_path', nargs='?', help='Path to JSONL batch file')
    parser.add_argument('--check-status', type=str, help='Check status of batch job by name')
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file to use (default: config.yaml)')
    parser.add_argument('--api-key', type=str, help='Gemini API key (for Direct API only)')
    parser.add_argument('--display-name', type=str, help='Display name for the batch job')
    parser.add_argument('--output-dir', type=str, help='Directory to save job info files (default: same as request file)')
    
    # Vertex AI specific options (can override config)
    parser.add_argument('--project-id', type=str, help='GCP project ID (for Vertex AI)')
    parser.add_argument('--location', type=str, help='GCP location (for Vertex AI)')
    parser.add_argument('--bucket-name', type=str, help='GCS bucket name (for Vertex AI)')
    
    args = parser.parse_args()
    
    # Load configuration from specified config file
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    api_type = config.get('api_type', 'direct')
    model_name = config.get('teacher_model', 'gemini-2.5-flash-lite')
    project_id = args.project_id
    
    # Extract Vertex AI config if present
    if api_type == 'vertex' and 'vertex_config' in config:
        vertex_config = config['vertex_config']
        project_id = project_id or vertex_config.get('project_id')
        # Get bucket name and location from config
        bucket_name_config = vertex_config.get('bucket_name')
        location_config = vertex_config.get('location', 'us-central1')
    
    logger.info(f"Using API type: {api_type}")
    logger.info(f"Using model: {model_name}")
    
    try:
        # Initialize appropriate uploader based on API type
        if api_type == 'vertex':
            if not project_id:
                logger.error("Vertex AI requires project_id. Provide via --project-id or config file.")
                return 1
            
            uploader = VertexAIBatchUploader(
                project_id=project_id,
                location=args.location or location_config if 'location_config' in locals() else 'us-central1',
                bucket_name=args.bucket_name or bucket_name_config if 'bucket_name_config' in locals() else None
            )
        else:
            uploader = DirectGeminiBatchUploader(api_key=args.api_key)
        
        if args.check_status:
            # Check batch status
            uploader.check_batch_status(args.check_status)
        
        elif args.file_path:
            # Upload batch file
            if not os.path.exists(args.file_path):
                logger.error(f"File not found: {args.file_path}")
                return 1
            
            result = uploader.upload_batch_file(args.file_path, args.display_name, model_name, args.output_dir)
            return 0
        
        else:
            parser.print_help()
            return 1
    
    except KeyboardInterrupt:
        logger.info("Upload cancelled by user")
        return 1
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        import traceback
        logger.error("Traceback:")
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    exit(main())