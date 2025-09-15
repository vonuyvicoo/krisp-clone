"""
Real-time audio processing pipeline for accent removal
"""

import numpy as np
import threading
import queue
import time
from typing import Optional, Callable
import noisereduce as nr
from scipy import signal

from audio_capture import AudioCapture, AudioPlayer
from feature_extraction import FeatureExtractor
from voice_conversion import RealTimeVoiceConverter
from config import *

class AudioBuffer:
    """Circular buffer for audio processing with overlap"""
    
    def __init__(self, buffer_size: int, overlap_size: int):
        self.buffer_size = buffer_size
        self.overlap_size = overlap_size
        self.buffer = np.zeros(buffer_size + overlap_size)
        self.write_pos = 0
        
    def add_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Add new audio chunk and return processed chunk with overlap"""
        chunk_size = len(chunk)
        
        # Shift buffer to make room for new chunk
        if self.write_pos + chunk_size > len(self.buffer):
            # Shift buffer left
            shift_amount = self.write_pos + chunk_size - len(self.buffer)
            self.buffer[:-shift_amount] = self.buffer[shift_amount:]
            self.write_pos -= shift_amount
        
        # Add new chunk
        self.buffer[self.write_pos:self.write_pos + chunk_size] = chunk
        
        # Extract processing chunk with overlap
        start_pos = max(0, self.write_pos - self.overlap_size)
        end_pos = self.write_pos + chunk_size
        processing_chunk = self.buffer[start_pos:end_pos].copy()
        
        self.write_pos += chunk_size
        
        return processing_chunk

class NoiseReduction:
    """Real-time noise reduction"""
    
    def __init__(self):
        self.noise_profile = None
        self.adaptation_rate = 0.1
        
    def update_noise_profile(self, audio: np.ndarray):
        """Update noise profile for adaptive noise reduction"""
        if self.noise_profile is None:
            self.noise_profile = np.abs(np.fft.fft(audio))
        else:
            current_spectrum = np.abs(np.fft.fft(audio))
            self.noise_profile = (1 - self.adaptation_rate) * self.noise_profile + \
                               self.adaptation_rate * current_spectrum
    
    def reduce_noise(self, audio: np.ndarray, stationary: bool = True) -> np.ndarray:
        """Apply noise reduction to audio"""
        try:
            if stationary and self.noise_profile is not None:
                # Use spectral subtraction for real-time processing
                return self.spectral_subtraction(audio)
            else:
                # Use noisereduce library for non-stationary noise
                return nr.reduce_noise(y=audio, sr=SAMPLE_RATE)
        except Exception as e:
            print(f"Error in noise reduction: {e}")
            return audio
    
    def spectral_subtraction(self, audio: np.ndarray) -> np.ndarray:
        """Simple spectral subtraction for noise reduction"""
        try:
            # Compute FFT
            spectrum = np.fft.fft(audio)
            magnitude = np.abs(spectrum)
            phase = np.angle(spectrum)
            
            # Spectral subtraction
            alpha = 2.0  # Over-subtraction factor
            beta = 0.1   # Spectral floor factor
            
            noise_magnitude = np.abs(self.noise_profile[:len(magnitude)])
            enhanced_magnitude = magnitude - alpha * noise_magnitude
            enhanced_magnitude = np.maximum(enhanced_magnitude, beta * magnitude)
            
            # Reconstruct signal
            enhanced_spectrum = enhanced_magnitude * np.exp(1j * phase)
            enhanced_audio = np.real(np.fft.ifft(enhanced_spectrum))
            
            return enhanced_audio
        except Exception as e:
            print(f"Error in spectral subtraction: {e}")
            return audio

class RealTimeAccentRemover:
    """Main real-time accent removal processor"""
    
    def __init__(self, model_path: Optional[str] = None):
        # Initialize components
        self.feature_extractor = FeatureExtractor()
        self.voice_converter = RealTimeVoiceConverter(model_path)
        self.noise_reducer = NoiseReduction()
        
        # Audio I/O
        self.audio_capture = AudioCapture(callback=self._audio_callback)
        self.audio_player = AudioPlayer()
        
        # Buffers and queues
        self.audio_buffer = AudioBuffer(CHUNK_SIZE * 2, CHUNK_SIZE // 2)
        self.processing_queue = queue.Queue(maxsize=10)
        self.output_queue = queue.Queue(maxsize=10)
        
        # Processing thread
        self.processing_thread = None
        self.is_processing = False
        
        # Performance monitoring
        self.latency_samples = []
        self.frame_count = 0
        
        # Settings
        self.noise_reduction_enabled = NOISE_REDUCTION
        self.gain_normalization_enabled = GAIN_NORMALIZATION
        
    def _audio_callback(self, audio_data: np.ndarray):
        """Callback function for incoming audio"""
        try:
            # Add timestamp for latency measurement
            timestamp = time.time()
            
            # Add to processing queue
            if not self.processing_queue.full():
                self.processing_queue.put((audio_data.copy(), timestamp))
            else:
                print("Warning: Processing queue full, dropping frame")
                
        except Exception as e:
            print(f"Error in audio callback: {e}")
    
    def _processing_worker(self):
        """Worker thread for audio processing"""
        while self.is_processing:
            try:
                # Get audio chunk from queue
                audio_chunk, timestamp = self.processing_queue.get(timeout=0.1)
                
                # Process audio
                processed_audio = self._process_audio_chunk(audio_chunk)
                
                # Calculate latency
                latency = time.time() - timestamp
                self.latency_samples.append(latency)
                if len(self.latency_samples) > 100:
                    self.latency_samples.pop(0)
                
                # Add to output queue
                if not self.output_queue.full():
                    self.output_queue.put(processed_audio)
                    
                self.frame_count += 1
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error in processing worker: {e}")
    
    def _process_audio_chunk(self, audio_chunk: np.ndarray) -> np.ndarray:
        """Process a single audio chunk with full voice conversion pipeline"""
        try:
            # Add to buffer with overlap
            buffered_audio = self.audio_buffer.add_chunk(audio_chunk)
            
            # Noise reduction
            if self.noise_reduction_enabled:
                try:
                    buffered_audio = self.noise_reducer.reduce_noise(buffered_audio)
                except Exception as e:
                    print(f"Noise reduction error: {e}")
            
            # Voice conversion (accent removal) - this is the main processing
            try:
                converted_audio = self.voice_converter.process_audio_chunk(
                    buffered_audio, self.feature_extractor
                )
                
                # Extract the new portion (without overlap) 
                chunk_size = len(audio_chunk)
                overlap_size = self.audio_buffer.overlap_size
                
                if len(converted_audio) >= chunk_size:
                    start_idx = len(converted_audio) - chunk_size
                    processed_chunk = converted_audio[start_idx:]
                else:
                    # If conversion failed or returned too little data, use original
                    processed_chunk = audio_chunk.copy()
                    print("Warning: Voice conversion returned insufficient data, using original")
                
            except Exception as e:
                print(f"Voice conversion error: {e}")
                # Fallback to original audio if voice conversion fails
                processed_chunk = audio_chunk.copy()
            
            # Gain normalization
            if self.gain_normalization_enabled:
                processed_chunk = self._normalize_gain(processed_chunk)
            
            # Safety check for audio levels
            if np.max(np.abs(processed_chunk)) < 0.001:
                print("Warning: Very quiet audio after processing")
                # Boost very quiet audio
                processed_chunk = processed_chunk * 5.0
                processed_chunk = np.clip(processed_chunk, -1.0, 1.0)
            
            # Debug: Print processing info occasionally
            if hasattr(self, '_debug_counter'):
                self._debug_counter += 1
            else:
                self._debug_counter = 0
                
            if self._debug_counter % 100 == 0:  # Every ~3 seconds at 16kHz/1024 chunks
                max_in = np.max(np.abs(audio_chunk))
                max_out = np.max(np.abs(processed_chunk))
                print(f"Processing: in={max_in:.3f} → out={max_out:.3f}")
            
            return processed_chunk
            
        except Exception as e:
            print(f"Error processing audio chunk: {e}")
            return audio_chunk  # Return original if error
    
    def _normalize_gain(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio gain"""
        try:
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                target_level = 0.7  # Target RMS level
                current_rms = np.sqrt(np.mean(audio ** 2))
                if current_rms > 0:
                    gain = target_level / current_rms
                    gain = min(gain, 1.0 / max_val)  # Prevent clipping
                    audio = audio * gain
            return audio
        except Exception as e:
            print(f"Error in gain normalization: {e}")
            return audio
    
    def _playback_worker(self):
        """Worker thread for audio playback"""
        while self.is_processing:
            try:
                # Get processed audio from queue
                processed_audio = self.output_queue.get(timeout=0.1)
                
                # Debug audio levels
                if len(processed_audio) > 0:
                    max_level = np.max(np.abs(processed_audio))
                    rms_level = np.sqrt(np.mean(processed_audio ** 2))
                    if max_level > 0.01:  # Only print for significant audio
                        print(f"Playing audio: max={max_level:.3f}, rms={rms_level:.3f}, len={len(processed_audio)}")
                
                # Play audio
                self.audio_player.play_audio(processed_audio)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error in playback worker: {e}")
    
    def start_processing(self, input_device: Optional[int] = None, 
                        output_device: Optional[int] = None) -> bool:
        """Start real-time accent removal"""
        if self.is_processing:
            print("Already processing")
            return True
        
        try:
            # Start audio capture
            if not self.audio_capture.start_recording(input_device):
                return False
            
            # Start audio playback
            if not self.audio_player.start_playback(output_device):
                self.audio_capture.stop_recording()
                return False
            
            # Start processing threads
            self.is_processing = True
            
            self.processing_thread = threading.Thread(target=self._processing_worker)
            self.processing_thread.daemon = True
            self.processing_thread.start()
            
            self.playback_thread = threading.Thread(target=self._playback_worker)
            self.playback_thread.daemon = True
            self.playback_thread.start()
            
            print("Started real-time accent removal")
            print(f"Sample rate: {SAMPLE_RATE} Hz")
            print(f"Chunk size: {CHUNK_SIZE} samples")
            print(f"Target latency: < {MAX_LATENCY * 1000:.1f} ms")
            
            return True
            
        except Exception as e:
            print(f"Error starting processing: {e}")
            self.stop_processing()
            return False
    
    def stop_processing(self):
        """Stop real-time processing"""
        if not self.is_processing:
            return
        
        self.is_processing = False
        
        # Stop audio I/O
        self.audio_capture.stop_recording()
        self.audio_player.stop_playback()
        
        # Wait for threads to finish
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=1.0)
        
        if hasattr(self, 'playback_thread') and self.playback_thread.is_alive():
            self.playback_thread.join(timeout=1.0)
        
        print("Stopped real-time accent removal")
    
    def get_performance_stats(self) -> dict:
        """Get performance statistics"""
        if not self.latency_samples:
            return {}
        
        avg_latency = np.mean(self.latency_samples)
        max_latency = np.max(self.latency_samples)
        min_latency = np.min(self.latency_samples)
        
        return {
            'frames_processed': self.frame_count,
            'average_latency_ms': avg_latency * 1000,
            'max_latency_ms': max_latency * 1000,
            'min_latency_ms': min_latency * 1000,
            'queue_size': self.processing_queue.qsize(),
            'output_queue_size': self.output_queue.qsize()
        }
    
    def list_audio_devices(self):
        """List available audio devices"""
        print("Available input devices:")
        devices = self.audio_capture.list_devices()
        for device in devices:
            print(f"  {device['index']}: {device['name']}")
        
        return devices
    
    def cleanup(self):
        """Clean up resources"""
        self.stop_processing()
        self.audio_capture.cleanup()
        self.audio_player.cleanup()

def test_real_time_processor():
    """Test real-time processing"""
    processor = RealTimeAccentRemover()
    
    try:
        # List devices
        processor.list_audio_devices()
        
        # Start processing
        print("\nStarting real-time accent removal...")
        print("Speak into your microphone. Press Ctrl+C to stop.")
        
        if processor.start_processing():
            # Run for a few seconds or until interrupted
            try:
                while True:
                    time.sleep(1)
                    stats = processor.get_performance_stats()
                    if stats:
                        print(f"Processed {stats['frames_processed']} frames, "
                              f"avg latency: {stats['average_latency_ms']:.1f}ms")
            except KeyboardInterrupt:
                print("\nStopping...")
        
        processor.stop_processing()
        
    finally:
        processor.cleanup()

if __name__ == "__main__":
    test_real_time_processor()
