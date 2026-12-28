"""
Industrial Video Facial Anonymization System
Main entry point with privacy enforcement and CLI interface.

Uses the production pipeline (pipeline/orchestrator.py) for video processing.
"""

import os
import sys
import uuid
import socket
import argparse
import logging
from pathlib import Path

# Project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# Configure logging — write to logs/ directory
os.makedirs(os.path.join(PROJECT_ROOT, "logs"), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(PROJECT_ROOT, 'logs', 'anonymization.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def check_internet_connection() -> bool:
    """
    Check for active internet connection.
    Privacy requirement: System must operate offline only.
    
    Returns:
        True if internet is detected, False otherwise
    """
    try:
        # Attempt connection to public DNS
        socket.create_connection(("8.8.8.8", 53), timeout=2)
        return True
    except OSError:
        pass
    
    try:
        # Fallback check
        socket.create_connection(("1.1.1.1", 53), timeout=2)
        return True
    except OSError:
        pass
    
    return False


def enforce_offline_mode(force_online: bool = False):
    """
    Enforce offline operation for privacy compliance.
    
    Args:
        force_online: Override offline check (NOT RECOMMENDED for production)
    """
    if check_internet_connection() and not force_online:
        print("\n" + "!"*70)
        print("  SECURITY ALERT: INTERNET CONNECTION DETECTED")
        print("!"*70)
        print("\n  FOR PRIVACY COMPLIANCE, THIS SYSTEM OPERATES OFFLINE ONLY.")
        print("  This ensures that:")
        print("    - No video data is transmitted to external servers")
        print("    - All processing occurs locally on your machine")
        print("    - Complete data sovereignty is maintained")
        print("\n  PLEASE DISCONNECT FROM THE NETWORK AND TRY AGAIN.")
        print("\n  To bypass this check (NOT RECOMMENDED):")
        print("    python main.py --force-online [other arguments]")
        print("\n" + "!"*70 + "\n")
        sys.exit(1)
    
    if force_online:
        logger.warning("OFFLINE MODE BYPASSED - This is not recommended for production use")


def print_banner():
    """Print application banner."""
    banner = """
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║     INDUSTRIAL VIDEO FACIAL ANONYMIZATION SYSTEM                    ║
║     Version 2.0.0                                                    ║
║                                                                      ║
║     Privacy-First | Local Processing | Production-Grade             ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""
    try:
        print(banner)
    except UnicodeEncodeError:
        # Fallback for consoles that don't support box-drawing characters
        print("\n" + "="*70)
        print("     INDUSTRIAL VIDEO FACIAL ANONYMIZATION SYSTEM")
        print("     Version 2.0.0")
        print("="*70 + "\n")


def main():
    """Main entry point for the anonymization system."""
    parser = argparse.ArgumentParser(
        description="Industrial Video Facial Anonymization System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single video
  python main.py --input video.mp4 --output anonymized.mp4
  
  # Launch interactive CLI dashboard
  python main.py --cli
  
  # Validate anonymization quality
  python main.py --validate --original video.mp4 --anonymized out.mp4
  
  # Use GPU acceleration
  python main.py --input video.mp4 --output out.mp4 --gpu
        """
    )
    
    # Processing modes
    parser.add_argument("--input", help="Path to input video file")
    parser.add_argument("--output", help="Path to save anonymized video")
    parser.add_argument("--source", help="Path to custom source face image (e.g. assets/source/synthetic_identity_2.png)")
    
    # Interface modes
    parser.add_argument("--cli", action="store_true", help="Launch CLI Dashboard")
    
    # Validation mode
    parser.add_argument("--validate", action="store_true", help="Run validation tests")
    parser.add_argument("--original", help="Path to original video (for validation)")
    parser.add_argument("--anonymized", help="Path to anonymized video (for validation)")
    
    # Options
    parser.add_argument("--gpu", action="store_true", help="Enable CUDA GPU acceleration")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration file")
    parser.add_argument("--force-online", action="store_true", 
                       help="Bypass internet check (NOT RECOMMENDED)")
    parser.add_argument("--no-privacy-check", action="store_true",
                       help="Skip privacy enforcement (DEVELOPMENT ONLY)")
    parser.add_argument("--max-frames", type=int, default=None,
                       help="Maximum frames to process (useful for quick tests)")
    parser.add_argument("--debug", action="store_true",
                       help="Keep partial outputs on tracking loss")
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Privacy enforcement (Phase 7 requirement)
    if not args.no_privacy_check:
        enforce_offline_mode(args.force_online)
    else:
        logger.warning("PRIVACY CHECK DISABLED - Development mode only")
    
    # Launch CLI Dashboard
    if args.cli:
        logger.info("Starting CLI Dashboard...")
        cli_path = os.path.join(PROJECT_ROOT, "cli", "dashboard.py")
        os.system(f'"{sys.executable}" "{cli_path}"')
        return
    
    # Validation mode
    if args.validate:
        if not args.original or not args.anonymized:
            logger.error("Validation requires --original and --anonymized arguments")
            sys.exit(1)
        
        logger.info("Running validation tests...")
        from src.validation import PrivacyValidator, ExpressionValidator
        
        # Privacy validation
        print("\n" + "="*70)
        print("PRIVACY VALIDATION")
        print("="*70)
        
        privacy_validator = PrivacyValidator()
        
        # Load sample frames
        import cv2
        cap_orig = cv2.VideoCapture(args.original)
        cap_anon = cv2.VideoCapture(args.anonymized)
        
        ret_orig, frame_orig = cap_orig.read()
        ret_anon, frame_anon = cap_anon.read()
        
        if ret_orig and ret_anon:
            result = privacy_validator.validate_anonymization(frame_orig, frame_anon)
            print(f"\nPrivacy Test: {result.get('message', 'N/A')}")
            print(f"Similarity Score: {result.get('similarity_score', 0):.4f}")
            print(f"Threshold: {result.get('threshold', 0):.4f}")
        
        cap_orig.release()
        cap_anon.release()
        
        # Expression validation
        print("\n" + "="*70)
        print("EXPRESSION PRESERVATION VALIDATION")
        print("="*70)
        
        expression_validator = ExpressionValidator()
        expr_results = expression_validator.validate_video_expressions(
            args.original, args.anonymized, sample_frames=50
        )
        
        print(f"\nSampled Frames: {expr_results.get('sampled_frames', 0)}")
        print(f"Average Correlation: {expr_results.get('average_correlation', 0):.4f}")
        print(f"Preservation Quality: {expr_results.get('preservation_quality', 'N/A')}")
        print("\n" + "="*70 + "\n")
        
        return
    
    # Single video processing (Production Pipeline)
    if args.input and args.output:
        logger.info(f"Processing video: {args.input}")
        
        from pipeline.orchestrator import Orchestrator
        
        # Set up execution providers
        if args.gpu:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            logger.info("GPU acceleration ENABLED")
        else:
            providers = ['CPUExecutionProvider']
            logger.info("Running on CPU")
        
        # Create workspace for this job
        job_id = str(uuid.uuid4())
        workspace_dir = os.path.join(PROJECT_ROOT, "workspace", job_id)
        os.makedirs(workspace_dir, exist_ok=True)
        
        # Copy input to workspace
        import shutil
        workspace_input = os.path.join(workspace_dir, "input.mp4")
        shutil.copy2(args.input, workspace_input)
        
        # Run production pipeline
        orchestrator = Orchestrator(providers=providers)
        stats = orchestrator.process_job(
            job_id=job_id,
            input_path=workspace_input,
            workspace_dir=workspace_dir,
            db=None,
            max_frames=args.max_frames,
            debug=args.debug or args.no_privacy_check,
            no_privacy_check=args.no_privacy_check,
            source_path=args.source,
        )
        
        # Copy final output to user-specified path
        output_in_workspace = os.path.join(workspace_dir, "output", "anonymized.mp4")
        if os.path.exists(output_in_workspace):
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            shutil.copy2(output_in_workspace, args.output)
        
        print("\n" + "="*70)
        print("PROCESSING COMPLETE")
        print("="*70)
        print(f"Output: {args.output}")
        print(f"Job ID: {job_id}")
        print(f"Frames: {stats.get('processed_frames', 0)}")
        print(f"Swapped: {stats.get('swapped_frames', 0)}")
        print(f"Processing Time: {stats.get('processing_time_sec', 0):.2f}s")
        print(f"FPS: {stats.get('fps', 0):.2f}")
        print(f"Status: {stats.get('status', 'UNKNOWN')}")
        print("="*70 + "\n")
        
        # Cleanup workspace
        if stats.get('status') == 'COMPLETED' and not args.debug:
            shutil.rmtree(workspace_dir, ignore_errors=True)
        
        return
    
    # No valid arguments - show help
    print("\n" + "="*70)
    print("USAGE EXAMPLES")
    print("="*70)
    print("\n1. Process a single video:")
    print("   python main.py --input video.mp4 --output anonymized.mp4")
    print("\n2. Process with GPU acceleration:")
    print("   python main.py --input video.mp4 --output out.mp4 --gpu")
    print("\n3. Launch CLI Dashboard:")
    print("   python main.py --cli")
    print("\n4. Validate anonymization:")
    print("   python main.py --validate --original video.mp4 --anonymized out.mp4")
    print("\nFor full help:")
    print("   python main.py --help")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
