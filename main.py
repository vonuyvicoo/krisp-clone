"""
Main entry point for Krisp AI Clone - Voice Accent Remover
"""

import sys
import argparse
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gui import AccentRemoverGUI
from real_time_processor import RealTimeAccentRemover
from config import *

def run_gui():
    """Run the GUI application"""
    print("Starting Krisp AI Clone GUI...")
    app = AccentRemoverGUI()
    app.run()

def run_cli():
    """Run command-line interface"""
    print("Starting Krisp AI Clone CLI...")
    processor = RealTimeAccentRemover()
    
    try:
        # List available devices
        print("\nAvailable audio devices:")
        devices = processor.list_audio_devices()
        for device in devices:
            print(f"  {device['index']}: {device['name']}")
        
        # Get user input for devices
        input_device = None
        output_device = None
        
        try:
            input_idx = input("\nEnter input device index (or press Enter for default): ").strip()
            if input_idx:
                input_device = int(input_idx)
        except ValueError:
            print("Invalid input device index, using default")
        
        try:
            output_idx = input("Enter output device index (or press Enter for default): ").strip()
            if output_idx:
                output_device = int(output_idx)
        except ValueError:
            print("Invalid output device index, using default")
        
        # Start processing
        print("\nStarting real-time accent removal...")
        print("Speak into your microphone. Press Ctrl+C to stop.")
        
        if processor.start_processing(input_device, output_device):
            try:
                import time
                while True:
                    time.sleep(1)
                    stats = processor.get_performance_stats()
                    if stats and stats['frames_processed'] > 0:
                        print(f"\rProcessed {stats['frames_processed']} frames, "
                              f"avg latency: {stats['average_latency_ms']:.1f}ms", end='')
            except KeyboardInterrupt:
                print("\n\nStopping...")
        else:
            print("Failed to start processing")
    
    finally:
        processor.cleanup()

def main():
    """Main function with argument parsing"""
    parser = argparse.ArgumentParser(description="Krisp AI Clone - Voice Accent Remover")
    parser.add_argument("--cli", action="store_true", 
                       help="Run in command-line mode instead of GUI")
    parser.add_argument("--model", type=str, 
                       help="Path to pre-trained model file")
    parser.add_argument("--config", type=str,
                       help="Path to configuration file")
    parser.add_argument("--test", action="store_true",
                       help="Run system tests")
    
    args = parser.parse_args()
    
    # Load custom config if provided
    if args.config:
        try:
            exec(open(args.config).read())
            print(f"Loaded configuration from {args.config}")
        except Exception as e:
            print(f"Error loading config: {e}")
    
    # Run tests if requested
    if args.test:
        run_tests()
        return
    
    # Choose interface mode
    if args.cli:
        run_cli()
    else:
        run_gui()

def run_tests():
    """Run system tests"""
    print("Running system tests...")
    
    try:
        # Test feature extraction
        print("Testing feature extraction...")
        from feature_extraction import test_feature_extraction
        test_feature_extraction()
        print("✓ Feature extraction test passed")
        
        # Test voice conversion
        print("Testing voice conversion...")
        from voice_conversion import test_voice_conversion
        test_voice_conversion()
        print("✓ Voice conversion test passed")
        
        # Test audio devices
        print("Testing audio devices...")
        from audio_capture import test_audio_devices
        test_audio_devices()
        print("✓ Audio device test passed")
        
        print("\n✓ All tests passed!")
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
