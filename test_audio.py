#!/usr/bin/env python3
"""
Simple audio test script to verify the pipeline works
"""

import time
import numpy as np
from audio_capture import AudioCapture, AudioPlayer
from config import *

def test_audio_passthrough():
    """Test simple audio passthrough"""
    print("🎵 Testing Audio Passthrough")
    print("=" * 40)
    
    # Initialize audio components
    capture = AudioCapture()
    player = AudioPlayer()
    
    # List devices
    print("\n🎧 Available Input Devices:")
    input_devices = capture.list_devices()
    for device in input_devices:
        print(f"  {device['index']}: {device['name']} ({device['channels']} ch)")
    
    print("\n🔊 Available Output Devices:")
    output_devices = capture.list_output_devices()
    for device in output_devices:
        print(f"  {device['index']}: {device['name']} ({device['channels']} ch)")
    
    # Get user input for devices
    print("\n" + "=" * 40)
    try:
        input_idx = input("Enter input device index (or press Enter for default): ").strip()
        input_device = int(input_idx) if input_idx else None
    except ValueError:
        input_device = None
        print("Using default input device")
    
    try:
        output_idx = input("Enter output device index (or press Enter for default): ").strip()
        output_device = int(output_idx) if output_idx else None
    except ValueError:
        output_device = None
        print("Using default output device")
    
    # Audio processing callback
    def audio_callback(audio_data):
        """Simple passthrough callback"""
        # Just pass the audio through with some gain
        processed = audio_data * 1.0  # Unity gain
        
        # Add to playback queue
        player.play_audio(processed)
    
    # Set up capture with callback
    capture.callback = audio_callback
    
    try:
        print(f"\n🚀 Starting audio passthrough...")
        print(f"Sample rate: {SAMPLE_RATE} Hz")
        print(f"Chunk size: {CHUNK_SIZE} samples")
        print(f"Latency: ~{CHUNK_SIZE/SAMPLE_RATE*1000:.1f} ms")
        print("\nSpeak into your microphone - you should hear yourself!")
        print("Press Ctrl+C to stop...")
        
        # Start audio streams
        if not capture.start_recording(input_device):
            print("❌ Failed to start recording")
            return
        
        if not player.start_playback(output_device):
            print("❌ Failed to start playback")
            capture.stop_recording()
            return
        
        print("✅ Audio streams started successfully!")
        
        # Run for a while
        start_time = time.time()
        frame_count = 0
        
        while True:
            time.sleep(0.1)
            frame_count += 1
            
            # Print status every 5 seconds
            if frame_count % 50 == 0:
                elapsed = time.time() - start_time
                print(f"Running for {elapsed:.1f}s - audio should be playing...")
                
    except KeyboardInterrupt:
        print("\n🛑 Stopping audio test...")
    
    finally:
        capture.stop_recording()
        player.stop_playback()
        capture.cleanup()
        player.cleanup()
        print("✅ Audio test completed!")

def test_audio_generation():
    """Test audio generation and playback"""
    print("\n🎵 Testing Audio Generation")
    print("=" * 40)
    
    player = AudioPlayer()
    
    # Get output device
    output_devices = player.list_output_devices()
    print("\n🔊 Available Output Devices:")
    for device in output_devices:
        print(f"  {device['index']}: {device['name']}")
    
    try:
        output_idx = input("Enter output device index (or press Enter for default): ").strip()
        output_device = int(output_idx) if output_idx else None
    except ValueError:
        output_device = None
    
    try:
        print(f"\n🎵 Generating test tones...")
        
        if not player.start_playback(output_device):
            print("❌ Failed to start playback")
            return
        
        # Generate and play test tones
        duration = 2.0  # seconds per tone
        frequencies = [440, 554, 659, 880]  # A, C#, E, A (A major chord)
        
        for i, freq in enumerate(frequencies):
            print(f"Playing {freq} Hz tone ({i+1}/{len(frequencies)})...")
            
            # Generate sine wave
            samples = int(SAMPLE_RATE * duration)
            t = np.linspace(0, duration, samples)
            tone = 0.3 * np.sin(2 * np.pi * freq * t).astype(np.float32)
            
            # Play in chunks
            chunk_samples = CHUNK_SIZE
            for start in range(0, len(tone), chunk_samples):
                end = min(start + chunk_samples, len(tone))
                chunk = tone[start:end]
                player.play_audio(chunk)
                time.sleep(chunk_samples / SAMPLE_RATE)  # Wait for chunk to play
        
        print("✅ Test tones completed!")
        
    except Exception as e:
        print(f"❌ Error during tone generation: {e}")
    
    finally:
        player.stop_playback()
        player.cleanup()

def main():
    """Main test function"""
    print("🔊 Audio Pipeline Test Suite")
    print("=" * 50)
    
    while True:
        print("\nChoose a test:")
        print("1. Audio Passthrough Test (microphone → speakers)")
        print("2. Audio Generation Test (test tones)")
        print("3. Exit")
        
        choice = input("\nEnter choice (1-3): ").strip()
        
        if choice == "1":
            test_audio_passthrough()
        elif choice == "2":
            test_audio_generation()
        elif choice == "3":
            break
        else:
            print("Invalid choice!")

if __name__ == "__main__":
    main()
