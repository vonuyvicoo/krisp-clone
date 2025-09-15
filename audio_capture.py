"""
Real-time audio capture and streaming module
"""

import pyaudio
import numpy as np
import threading
import queue
import time
from typing import Callable, Optional
from config import *

class AudioCapture:
    """Real-time audio capture with callback processing"""
    
    def __init__(self, callback: Optional[Callable] = None):
        self.callback = callback
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.is_recording = False
        self.audio_queue = queue.Queue()
        
    def list_devices(self):
        """List available audio input devices"""
        devices = []
        for i in range(self.audio.get_device_count()):
            info = self.audio.get_device_info_by_index(i)
            if info['maxInputChannels'] > 0:
                devices.append({
                    'index': i,
                    'name': info['name'],
                    'channels': info['maxInputChannels'],
                    'sample_rate': info['defaultSampleRate'],
                    'type': 'input'
                })
        return devices
    
    def list_output_devices(self):
        """List available audio output devices"""
        devices = []
        for i in range(self.audio.get_device_count()):
            info = self.audio.get_device_info_by_index(i)
            if info['maxOutputChannels'] > 0:
                devices.append({
                    'index': i,
                    'name': info['name'],
                    'channels': info['maxOutputChannels'],
                    'sample_rate': info['defaultSampleRate'],
                    'type': 'output'
                })
        return devices
    
    def audio_callback(self, in_data, frame_count, time_info, status):
        """PyAudio callback function"""
        if status:
            print(f"Audio callback status: {status}")
        
        # Convert byte data to numpy array
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        
        # Debug: Check input audio levels
        if len(audio_data) > 0:
            max_level = np.max(np.abs(audio_data))
            if max_level > 0.01:  # Only log significant audio
                print(f"Input audio: max={max_level:.3f}, len={len(audio_data)}")
        
        # Add to queue for processing
        self.audio_queue.put(audio_data)
        
        # Call user callback if provided
        if self.callback:
            try:
                self.callback(audio_data)
            except Exception as e:
                print(f"Error in audio callback: {e}")
        
        return (None, pyaudio.paContinue)
    
    def start_recording(self, device_index: Optional[int] = None):
        """Start real-time audio capture"""
        if self.is_recording:
            print("Already recording")
            return
        
        try:
            self.stream = self.audio.open(
                format=pyaudio.paFloat32,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=CHUNK_SIZE,
                stream_callback=self.audio_callback
            )
            
            self.stream.start_stream()
            self.is_recording = True
            print(f"Started recording at {SAMPLE_RATE}Hz")
            
        except Exception as e:
            print(f"Error starting audio capture: {e}")
            return False
        
        return True
    
    def stop_recording(self):
        """Stop audio capture"""
        if not self.is_recording:
            return
        
        self.is_recording = False
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        
        print("Stopped recording")
    
    def get_audio_chunk(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """Get the next audio chunk from the queue"""
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def cleanup(self):
        """Clean up audio resources"""
        self.stop_recording()
        self.audio.terminate()

class AudioPlayer:
    """Real-time audio playback"""
    
    def __init__(self):
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.is_playing = False
        self.playback_queue = queue.Queue()
        
    def start_playback(self, device_index: Optional[int] = None):
        """Start real-time audio playback"""
        if self.is_playing:
            return
        
        try:
            self.stream = self.audio.open(
                format=pyaudio.paFloat32,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                output=True,
                output_device_index=device_index,
                frames_per_buffer=CHUNK_SIZE,
                stream_callback=self.playback_callback
            )
            
            self.stream.start_stream()
            self.is_playing = True
            print("Started audio playback")
            
        except Exception as e:
            print(f"Error starting audio playback: {e}")
            return False
        
        return True
    
    def playback_callback(self, in_data, frame_count, time_info, status):
        """PyAudio playback callback"""
        if status:
            print(f"Playback callback status: {status}")
            
        try:
            audio_data = self.playback_queue.get_nowait()
            
            # Debug: Check audio levels
            if len(audio_data) > 0:
                max_level = np.max(np.abs(audio_data))
                if max_level > 0.01:  # Only log significant audio
                    print(f"Playback callback: received audio max={max_level:.3f}, len={len(audio_data)}")
            
            # Ensure the data is the right size
            if len(audio_data) < frame_count:
                # Pad with zeros if too short
                padded = np.zeros(frame_count, dtype=np.float32)
                padded[:len(audio_data)] = audio_data
                audio_data = padded
            elif len(audio_data) > frame_count:
                # Truncate if too long
                audio_data = audio_data[:frame_count]
            
            return (audio_data.tobytes(), pyaudio.paContinue)
        except queue.Empty:
            # No data available, output silence
            silence = np.zeros(frame_count, dtype=np.float32)
            return (silence.tobytes(), pyaudio.paContinue)
        except Exception as e:
            print(f"Error in playback callback: {e}")
            silence = np.zeros(frame_count, dtype=np.float32)
            return (silence.tobytes(), pyaudio.paContinue)
    
    def play_audio(self, audio_data: np.ndarray):
        """Add audio data to playback queue"""
        self.playback_queue.put(audio_data)
    
    def stop_playback(self):
        """Stop audio playback"""
        if not self.is_playing:
            return
        
        self.is_playing = False
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        
        print("Stopped audio playback")
    
    def cleanup(self):
        """Clean up audio resources"""
        self.stop_playback()
        self.audio.terminate()

# Test functions
def test_audio_devices():
    """Test function to list available audio devices"""
    capture = AudioCapture()
    devices = capture.list_devices()
    print("Available audio input devices:")
    for device in devices:
        print(f"  {device['index']}: {device['name']} ({device['channels']} channels)")
    capture.cleanup()

if __name__ == "__main__":
    test_audio_devices()
