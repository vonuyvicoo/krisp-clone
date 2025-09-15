# Krisp AI Clone - Voice Accent Remover

A real-time voice accent removal system that neutralizes accents while preserving the original speaker's voice characteristics.

## Features

-   Real-time audio processing
-   Accent neutralization while preserving speaker identity
-   Low-latency voice conversion
-   Easy-to-use GUI interface
-   Privacy-focused (on-device processing)

## Installation

1. Install Python 3.8 or higher
2. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Run the main application:

```bash
python main.py
```

## Technical Components

-   **Audio Capture**: Real-time microphone input using PyAudio
-   **Feature Extraction**: MFCC and prosodic features using librosa
-   **Voice Conversion**: Neural voice conversion model
-   **Accent Neutralization**: Machine learning-based accent removal
-   **Real-time Processing**: Optimized for low-latency streaming

## Architecture

The system uses a multi-stage pipeline:

1. Audio capture and preprocessing
2. Feature extraction (MFCC, pitch, energy)
3. Accent analysis and neutralization
4. Voice synthesis with preserved speaker characteristics
5. Real-time output streaming
