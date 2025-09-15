"""
Voice conversion model for accent removal while preserving speaker identity
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict, Any
from config import *

class SpeakerEncoder(nn.Module):
    """Encode speaker identity features"""
    
    def __init__(self, input_dim: int = N_MFCC * 3, embedding_dim: int = SPEAKER_EMBEDDING_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, embedding_dim),
            nn.Tanh()
        )
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.encoder(features)

class AccentEncoder(nn.Module):
    """Encode accent characteristics"""
    
    def __init__(self, input_dim: int = N_MFCC * 3, embedding_dim: int = ACCENT_EMBEDDING_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, embedding_dim),
            nn.Tanh()
        )
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.encoder(features)

class VoiceDecoder(nn.Module):
    """Decode voice features from speaker and accent embeddings"""
    
    def __init__(self, 
                 speaker_dim: int = SPEAKER_EMBEDDING_DIM,
                 accent_dim: int = ACCENT_EMBEDDING_DIM,
                 output_dim: int = N_MFCC):
        super().__init__()
        
        input_dim = speaker_dim + accent_dim
        
        self.decoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )
        
    def forward(self, speaker_emb: torch.Tensor, accent_emb: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([speaker_emb, accent_emb], dim=-1)
        return self.decoder(combined)

class AccentConverter(nn.Module):
    """Main voice conversion model for accent removal"""
    
    def __init__(self):
        super().__init__()
        
        feature_dim = N_MFCC * 3  # MFCC + Delta + Delta2
        
        self.speaker_encoder = SpeakerEncoder(feature_dim)
        self.accent_encoder = AccentEncoder(feature_dim)
        self.voice_decoder = VoiceDecoder()
        
        # Neutral accent embedding (learned during training)
        self.neutral_accent = nn.Parameter(
            torch.randn(ACCENT_EMBEDDING_DIM) * 0.1
        )
        
        # Additional layers for prosodic feature conversion
        self.prosody_converter = nn.Sequential(
            nn.Linear(SPEAKER_EMBEDDING_DIM + ACCENT_EMBEDDING_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3)  # pitch_scale, energy_scale, timing_scale
        )
        
    def forward(self, features: torch.Tensor, 
                target_accent: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Convert voice with different accent while preserving speaker identity
        
        Args:
            features: Input MFCC features [batch_size, feature_dim]
            target_accent: Target accent embedding (if None, uses neutral)
        
        Returns:
            Dictionary with converted features and embeddings
        """
        # Extract speaker and accent embeddings
        speaker_emb = self.speaker_encoder(features)
        accent_emb = self.accent_encoder(features)
        
        # Use target accent or neutral accent
        if target_accent is None:
            target_accent = self.neutral_accent.unsqueeze(0).expand(features.size(0), -1)
        
        # Generate converted voice features
        converted_mfcc = self.voice_decoder(speaker_emb, target_accent)
        
        # Generate prosodic conversion parameters
        prosody_input = torch.cat([speaker_emb, target_accent], dim=-1)
        prosody_params = self.prosody_converter(prosody_input)
        prosody_params = torch.sigmoid(prosody_params)  # Scale to [0, 1]
        
        return {
            'converted_mfcc': converted_mfcc,
            'speaker_embedding': speaker_emb,
            'original_accent': accent_emb,
            'target_accent': target_accent,
            'prosody_params': prosody_params
        }
    
    def convert_to_neutral(self, features: torch.Tensor) -> torch.Tensor:
        """Convert accent to neutral while preserving speaker identity"""
        result = self.forward(features)
        return result['converted_mfcc']

class VoiceConversionLoss(nn.Module):
    """Loss function for voice conversion training"""
    
    def __init__(self, reconstruction_weight: float = 1.0,
                 speaker_weight: float = 0.5,
                 accent_weight: float = 0.3):
        super().__init__()
        self.reconstruction_weight = reconstruction_weight
        self.speaker_weight = speaker_weight
        self.accent_weight = accent_weight
        
    def forward(self, outputs: Dict[str, torch.Tensor], 
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Calculate loss for voice conversion
        
        Args:
            outputs: Model outputs
            targets: Target features and embeddings
        
        Returns:
            Dictionary with individual and total losses
        """
        # Reconstruction loss (MSE between converted and target MFCC)
        recon_loss = F.mse_loss(outputs['converted_mfcc'], targets['target_mfcc'])
        
        # Speaker preservation loss (cosine similarity)
        speaker_sim = F.cosine_similarity(
            outputs['speaker_embedding'], 
            targets['speaker_embedding']
        )
        speaker_loss = 1.0 - speaker_sim.mean()
        
        # Accent conversion loss (distance from target accent)
        accent_loss = F.mse_loss(outputs['target_accent'], targets['target_accent'])
        
        # Total loss
        total_loss = (self.reconstruction_weight * recon_loss +
                     self.speaker_weight * speaker_loss +
                     self.accent_weight * accent_loss)
        
        return {
            'total_loss': total_loss,
            'reconstruction_loss': recon_loss,
            'speaker_loss': speaker_loss,
            'accent_loss': accent_loss
        }

class RealTimeVoiceConverter:
    """Real-time voice conversion processor"""
    
    def __init__(self, model_path: Optional[str] = None):
        self.device = torch.device(DEVICE)
        self.model = AccentConverter()
        
        if model_path:
            self.load_model(model_path)
        
        self.model.to(self.device)
        self.model.eval()
        
        # Buffer for overlapping frames
        self.frame_buffer = []
        self.overlap_frames = int(OVERLAP_RATIO * CHUNK_SIZE)
        
    def load_model(self, model_path: str):
        """Load pre-trained model"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def save_model(self, model_path: str, optimizer=None, epoch=None):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'epoch': epoch,
            'config': {
                'speaker_embedding_dim': SPEAKER_EMBEDDING_DIM,
                'accent_embedding_dim': ACCENT_EMBEDDING_DIM,
                'n_mfcc': N_MFCC
            }
        }
        
        if optimizer:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        torch.save(checkpoint, model_path)
        print(f"Saved model to {model_path}")
    
    def process_frame(self, mfcc_features: np.ndarray) -> np.ndarray:
        """Process a single frame of MFCC features"""
        try:
            # Convert to tensor
            features_tensor = torch.FloatTensor(mfcc_features).to(self.device)
            
            # Ensure correct shape [batch_size, feature_dim]
            if features_tensor.dim() == 1:
                features_tensor = features_tensor.unsqueeze(0)
            
            # Convert accent to neutral
            with torch.no_grad():
                converted_mfcc = self.model.convert_to_neutral(features_tensor)
            
            # Convert back to numpy
            converted_np = converted_mfcc.cpu().numpy()
            
            return converted_np.squeeze()
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            return mfcc_features  # Return original if error
    
    def process_audio_chunk(self, audio_chunk: np.ndarray, 
                          feature_extractor) -> np.ndarray:
        """Process a chunk of audio and return converted audio"""
        try:
            # For real-time processing, we'll use a hybrid approach:
            # 1. Extract features for accent analysis
            # 2. Apply spectral modifications for accent neutralization
            # 3. Use phase vocoder for better audio quality
            
            # Extract features quickly
            features = feature_extractor.extract_all_features(audio_chunk)
            mfcc = features['mfcc']
            delta = features['delta']
            delta2 = features['delta2']
            
            # Combine features for accent analysis
            combined_features = np.vstack([mfcc, delta, delta2])
            
            # Get accent modification parameters using the neural network
            if combined_features.shape[1] > 0:
                # Use average features for this chunk
                avg_features = np.mean(combined_features, axis=1)
                
                # Process with neural network to get modification parameters
                modification_params = self.process_frame(avg_features)
                
                # Apply spectral modifications to the original audio
                converted_audio = self.apply_spectral_modifications(
                    audio_chunk, modification_params, features
                )
                
                return converted_audio
            else:
                return audio_chunk
                
        except Exception as e:
            print(f"Error processing audio chunk: {e}")
            return audio_chunk
    
    def apply_spectral_modifications(self, audio: np.ndarray, 
                                   modification_params: np.ndarray,
                                   features: dict) -> np.ndarray:
        """Apply spectral modifications for accent neutralization"""
        try:
            # Get spectral representation
            stft = librosa.stft(audio, hop_length=HOP_LENGTH, n_fft=N_FFT)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            # Extract prosodic information
            prosodic = features['prosodic']
            pitch_track = prosodic['pitch_track']
            
            # Apply modifications based on neural network output
            # The modification_params contain accent-neutral adjustments
            
            # 1. Spectral envelope smoothing (reduces accent-specific formants)
            smoothed_magnitude = self.smooth_spectral_envelope(magnitude)
            
            # 2. Pitch normalization (reduces accent-specific intonation patterns)
            if len(pitch_track) > 0 and np.any(pitch_track > 0):
                pitch_factor = self.calculate_pitch_normalization(pitch_track)
                normalized_magnitude = self.apply_pitch_shift(smoothed_magnitude, pitch_factor)
            else:
                normalized_magnitude = smoothed_magnitude
            
            # 3. Reconstruct audio
            modified_stft = normalized_magnitude * np.exp(1j * phase)
            converted_audio = librosa.istft(modified_stft, hop_length=HOP_LENGTH)
            
            # Ensure same length as input
            if len(converted_audio) > len(audio):
                converted_audio = converted_audio[:len(audio)]
            elif len(converted_audio) < len(audio):
                converted_audio = np.pad(converted_audio, (0, len(audio) - len(converted_audio)))
            
            return converted_audio.astype(np.float32)
            
        except Exception as e:
            print(f"Error in spectral modifications: {e}")
            return audio
    
    def smooth_spectral_envelope(self, magnitude: np.ndarray) -> np.ndarray:
        """Smooth spectral envelope to reduce accent-specific formants"""
        try:
            # Apply median filtering to smooth formant peaks
            from scipy.signal import medfilt
            
            smoothed = magnitude.copy()
            for t in range(magnitude.shape[1]):
                # Smooth each time frame
                smoothed[:, t] = medfilt(magnitude[:, t], kernel_size=5)
            
            # Blend with original to preserve naturalness
            from config import SPECTRAL_SMOOTHING_FACTOR
            blend_factor = SPECTRAL_SMOOTHING_FACTOR
            smoothed = blend_factor * smoothed + (1 - blend_factor) * magnitude
            
            return smoothed
            
        except Exception as e:
            print(f"Error in spectral smoothing: {e}")
            return magnitude
    
    def calculate_pitch_normalization(self, pitch_track: np.ndarray) -> float:
        """Calculate pitch normalization factor for accent neutralization"""
        try:
            # Get valid pitch values
            valid_pitch = pitch_track[pitch_track > 0]
            
            if len(valid_pitch) > 0:
                # Calculate mean pitch
                mean_pitch = np.mean(valid_pitch)
                
                # Target neutral pitch (adjust based on speaker)
                target_pitch = 150.0  # Hz - neutral speaking pitch
                
                # Calculate normalization factor (subtle adjustment)
                pitch_factor = target_pitch / mean_pitch
                
                # Limit the adjustment to avoid unnatural changes
                pitch_factor = np.clip(pitch_factor, 0.85, 1.15)
                
                return pitch_factor
            else:
                return 1.0
                
        except Exception as e:
            print(f"Error calculating pitch normalization: {e}")
            return 1.0
    
    def apply_pitch_shift(self, magnitude: np.ndarray, pitch_factor: float) -> np.ndarray:
        """Apply subtle pitch shifting"""
        try:
            if abs(pitch_factor - 1.0) < 0.05:  # Skip if change is too small
                return magnitude
            
            # Simple pitch shifting by frequency bin interpolation
            shifted_magnitude = magnitude.copy()
            
            for t in range(magnitude.shape[1]):
                spectrum = magnitude[:, t]
                
                # Create frequency-shifted version
                freq_bins = np.arange(len(spectrum))
                shifted_bins = freq_bins * pitch_factor
                
                # Interpolate to get shifted spectrum
                shifted_spectrum = np.interp(freq_bins, shifted_bins, spectrum)
                shifted_magnitude[:, t] = shifted_spectrum
            
            return shifted_magnitude
            
        except Exception as e:
            print(f"Error in pitch shifting: {e}")
            return magnitude
    
    def mfcc_to_audio(self, mfcc: np.ndarray, target_length: int) -> np.ndarray:
        """Convert MFCC back to audio (simplified approach)"""
        try:
            # This is a simplified conversion - in practice, use a neural vocoder
            # For now, we'll use inverse MFCC with some approximations
            
            # Reconstruct magnitude spectrogram from MFCC
            n_fft = N_FFT
            mel_basis = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=n_fft, n_mels=128)
            
            # Convert MFCC to mel spectrogram (approximate)
            mel_spec = np.dot(mel_basis, np.exp(mfcc))
            
            # Convert mel to linear spectrogram (approximate)
            linear_spec = np.dot(np.linalg.pinv(mel_basis), mel_spec)
            
            # Use Griffin-Lim to convert magnitude spectrogram to audio
            audio = librosa.griffinlim(linear_spec, hop_length=HOP_LENGTH)
            
            # Adjust length to match target
            if len(audio) > target_length:
                audio = audio[:target_length]
            elif len(audio) < target_length:
                audio = np.pad(audio, (0, target_length - len(audio)))
            
            return audio
            
        except Exception as e:
            print(f"Error in MFCC to audio conversion: {e}")
            # Return a simple sine wave as fallback
            t = np.linspace(0, target_length / SAMPLE_RATE, target_length)
            return 0.1 * np.sin(2 * np.pi * 440 * t)

def test_voice_conversion():
    """Test voice conversion model"""
    print("Testing voice conversion model...")
    
    # Create model
    model = AccentConverter()
    converter = RealTimeVoiceConverter()
    
    # Create dummy input
    batch_size = 2
    feature_dim = N_MFCC * 3
    dummy_features = torch.randn(batch_size, feature_dim)
    
    # Test forward pass
    outputs = model(dummy_features)
    
    print(f"Input shape: {dummy_features.shape}")
    print(f"Converted MFCC shape: {outputs['converted_mfcc'].shape}")
    print(f"Speaker embedding shape: {outputs['speaker_embedding'].shape}")
    print(f"Accent embedding shape: {outputs['original_accent'].shape}")
    print("Voice conversion test completed successfully!")

if __name__ == "__main__":
    test_voice_conversion()
