"""
Configuration settings for the Krisp AI Clone
"""

import torch

# Audio settings
SAMPLE_RATE = 16000  # 16kHz for speech processing
CHUNK_SIZE = 1024    # Audio buffer size
CHANNELS = 1         # Mono audio
FORMAT = 'float32'   # Audio format

# Feature extraction settings
N_MFCC = 13          # Number of MFCC coefficients
N_FFT = 2048         # FFT window size
HOP_LENGTH = 512     # Hop length for STFT
WIN_LENGTH = 2048    # Window length

# Model settings - Auto-detect best device
def get_device():
    if torch.backends.mps.is_available():
        return 'mps'  # Apple M1/M2 GPU
    elif torch.cuda.is_available():
        return 'cuda'  # NVIDIA GPU
    else:
        return 'cpu'   # CPU fallback

DEVICE = get_device()
MODEL_PATH = 'models/'
CHECKPOINT_PATH = 'checkpoints/'

# Processing settings
FRAME_DURATION = 0.032  # 32ms frames
OVERLAP_RATIO = 0.5     # 50% overlap between frames
MAX_LATENCY = 0.1       # Maximum acceptable latency in seconds

# Voice conversion settings
SPEAKER_EMBEDDING_DIM = 256
ACCENT_EMBEDDING_DIM = 128
HIDDEN_DIM = 512
NUM_LAYERS = 4

# Audio enhancement settings
NOISE_REDUCTION = True
GAIN_NORMALIZATION = True
PRE_EMPHASIS = 0.97

# Voice processing modes
VOICE_PROCESSING_MODE = "spectral"  # Options: "passthrough", "spectral", "neural"
SPECTRAL_SMOOTHING_FACTOR = 0.3     # How much spectral smoothing to apply (0.0-1.0)
PITCH_NORMALIZATION_ENABLED = True  # Enable pitch normalization for accent removal

# GUI settings
WINDOW_TITLE = "Krisp AI Clone - Voice Accent Remover"
WINDOW_SIZE = (800, 600)
THEME = "dark"

# Print device info
print(f"Using device: {DEVICE}")
if DEVICE == 'mps':
    print("🚀 Apple M1/M2 GPU acceleration enabled!")
elif DEVICE == 'cuda':
    print(f"🚀 NVIDIA GPU acceleration enabled: {torch.cuda.get_device_name()}")
else:
    print("💻 Using CPU (consider upgrading to GPU for faster training)")
