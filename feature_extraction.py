"""
Audio feature extraction for voice processing
"""

import numpy as np
import librosa
import scipy.signal
from typing import Tuple, Dict, Any
from config import *

class FeatureExtractor:
    """Extract various audio features for voice processing"""
    
    def __init__(self):
        self.sample_rate = SAMPLE_RATE
        self.n_mfcc = N_MFCC
        self.n_fft = N_FFT
        self.hop_length = HOP_LENGTH
        self.win_length = WIN_LENGTH
        
        # Pre-emphasis filter
        self.pre_emphasis = PRE_EMPHASIS
        
    def preprocess_audio(self, audio: np.ndarray) -> np.ndarray:
        """Preprocess audio signal"""
        # Normalize audio
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        
        # Apply pre-emphasis filter
        if self.pre_emphasis > 0:
            audio = np.append(audio[0], audio[1:] - self.pre_emphasis * audio[:-1])
        
        return audio
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features"""
        try:
            mfccs = librosa.feature.mfcc(
                y=audio,
                sr=self.sample_rate,
                n_mfcc=self.n_mfcc,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length
            )
            return mfccs
        except Exception as e:
            print(f"Error extracting MFCC: {e}")
            return np.zeros((self.n_mfcc, 1))
    
    def extract_delta_features(self, mfccs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract delta and delta-delta features"""
        try:
            delta = librosa.feature.delta(mfccs)
            delta2 = librosa.feature.delta(mfccs, order=2)
            return delta, delta2
        except Exception as e:
            print(f"Error extracting delta features: {e}")
            return np.zeros_like(mfccs), np.zeros_like(mfccs)
    
    def extract_pitch(self, audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract fundamental frequency (pitch) and voicing probability"""
        try:
            # Use piptrack for pitch detection
            pitches, magnitudes = librosa.piptrack(
                y=audio,
                sr=self.sample_rate,
                hop_length=self.hop_length
            )
            
            # Extract the most prominent pitch at each time frame
            pitch_track = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t] if magnitudes[index, t] > 0 else 0
                pitch_track.append(pitch)
            
            pitch_track = np.array(pitch_track)
            
            # Estimate voicing probability based on pitch stability
            voicing = np.where(pitch_track > 0, 1.0, 0.0)
            
            return pitch_track, voicing
        except Exception as e:
            print(f"Error extracting pitch: {e}")
            return np.zeros(1), np.zeros(1)
    
    def extract_spectral_features(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract spectral features"""
        try:
            # Spectral centroid
            spectral_centroid = librosa.feature.spectral_centroid(
                y=audio, sr=self.sample_rate, hop_length=self.hop_length
            )[0]
            
            # Spectral rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(
                y=audio, sr=self.sample_rate, hop_length=self.hop_length
            )[0]
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(
                audio, hop_length=self.hop_length
            )[0]
            
            # Spectral bandwidth
            spectral_bandwidth = librosa.feature.spectral_bandwidth(
                y=audio, sr=self.sample_rate, hop_length=self.hop_length
            )[0]
            
            # RMS energy
            rms = librosa.feature.rms(
                y=audio, hop_length=self.hop_length
            )[0]
            
            return {
                'spectral_centroid': spectral_centroid,
                'spectral_rolloff': spectral_rolloff,
                'zero_crossing_rate': zcr,
                'spectral_bandwidth': spectral_bandwidth,
                'rms_energy': rms
            }
        except Exception as e:
            print(f"Error extracting spectral features: {e}")
            return {
                'spectral_centroid': np.zeros(1),
                'spectral_rolloff': np.zeros(1),
                'zero_crossing_rate': np.zeros(1),
                'spectral_bandwidth': np.zeros(1),
                'rms_energy': np.zeros(1)
            }
    
    def extract_prosodic_features(self, audio: np.ndarray) -> Dict[str, Any]:
        """Extract prosodic features (pitch, energy, timing)"""
        pitch, voicing = self.extract_pitch(audio)
        spectral_features = self.extract_spectral_features(audio)
        
        # Calculate prosodic statistics
        pitch_stats = {
            'pitch_mean': np.mean(pitch[pitch > 0]) if np.any(pitch > 0) else 0,
            'pitch_std': np.std(pitch[pitch > 0]) if np.any(pitch > 0) else 0,
            'pitch_range': np.ptp(pitch[pitch > 0]) if np.any(pitch > 0) else 0,
            'voicing_rate': np.mean(voicing)
        }
        
        energy_stats = {
            'energy_mean': np.mean(spectral_features['rms_energy']),
            'energy_std': np.std(spectral_features['rms_energy']),
            'energy_range': np.ptp(spectral_features['rms_energy'])
        }
        
        return {
            'pitch_track': pitch,
            'voicing': voicing,
            'pitch_stats': pitch_stats,
            'energy_stats': energy_stats,
            'spectral_features': spectral_features
        }
    
    def extract_all_features(self, audio: np.ndarray) -> Dict[str, Any]:
        """Extract all features for voice processing"""
        # Preprocess audio
        audio = self.preprocess_audio(audio)
        
        # Extract MFCC features
        mfccs = self.extract_mfcc(audio)
        delta, delta2 = self.extract_delta_features(mfccs)
        
        # Extract prosodic features
        prosodic = self.extract_prosodic_features(audio)
        
        # Combine all features
        features = {
            'mfcc': mfccs,
            'delta': delta,
            'delta2': delta2,
            'prosodic': prosodic,
            'audio_length': len(audio),
            'frame_count': mfccs.shape[1]
        }
        
        return features
    
    def features_to_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """Convert feature dictionary to a flat vector for ML models"""
        vectors = []
        
        # MFCC statistics (mean, std)
        mfcc_mean = np.mean(features['mfcc'], axis=1)
        mfcc_std = np.std(features['mfcc'], axis=1)
        vectors.extend([mfcc_mean, mfcc_std])
        
        # Delta statistics
        delta_mean = np.mean(features['delta'], axis=1)
        delta_std = np.std(features['delta'], axis=1)
        vectors.extend([delta_mean, delta_std])
        
        # Prosodic statistics
        prosodic = features['prosodic']
        pitch_stats = list(prosodic['pitch_stats'].values())
        energy_stats = list(prosodic['energy_stats'].values())
        vectors.extend([pitch_stats, energy_stats])
        
        # Spectral feature statistics
        spectral = prosodic['spectral_features']
        for key in spectral:
            spec_mean = np.mean(spectral[key])
            spec_std = np.std(spectral[key])
            vectors.extend([[spec_mean], [spec_std]])
        
        # Flatten everything
        feature_vector = np.concatenate([np.array(v).flatten() for v in vectors])
        
        return feature_vector

def test_feature_extraction():
    """Test feature extraction with synthetic audio"""
    # Generate test signal
    duration = 1.0  # 1 second
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration))
    frequency = 440  # A4 note
    audio = 0.5 * np.sin(2 * np.pi * frequency * t)
    
    # Add some noise
    audio += 0.1 * np.random.normal(0, 1, len(audio))
    
    # Extract features
    extractor = FeatureExtractor()
    features = extractor.extract_all_features(audio)
    
    print("Feature extraction test:")
    print(f"MFCC shape: {features['mfcc'].shape}")
    print(f"Pitch mean: {features['prosodic']['pitch_stats']['pitch_mean']:.2f} Hz")
    print(f"Energy mean: {features['prosodic']['energy_stats']['energy_mean']:.4f}")
    
    # Convert to feature vector
    feature_vector = extractor.features_to_vector(features)
    print(f"Feature vector length: {len(feature_vector)}")

if __name__ == "__main__":
    test_feature_extraction()
