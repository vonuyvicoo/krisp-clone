#!/bin/bash

# Installation script for Krisp AI Clone

echo "Installing Krisp AI Clone - Voice Accent Remover"
echo "================================================="

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Check if Python 3.8+ is installed
if ! python3 -c "import sys; assert sys.version_info >= (3, 8)" 2>/dev/null; then
    echo "Error: Python 3.8 or higher is required"
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install system dependencies (macOS)
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo "Installing macOS dependencies..."
    
    # Check if Homebrew is installed
    if ! command -v brew &> /dev/null; then
        echo "Homebrew not found. Please install Homebrew first:"
        echo "/bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
        exit 1
    fi
    
    # Install audio dependencies
    brew install portaudio
    brew install ffmpeg
fi

# Install Python dependencies
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Install PyTorch (CPU version)
echo "Installing PyTorch..."
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# Create directories
echo "Creating directories..."
mkdir -p models
mkdir -p checkpoints
mkdir -p data

# Download pre-trained models (if available)
echo "Setting up models..."
# Note: You would add model download links here when available

# Test installation
echo "Testing installation..."
python -c "
import torch
import librosa
import numpy as np
import pyaudio
print('✓ All dependencies imported successfully')
"

if [ $? -eq 0 ]; then
    echo ""
    echo "Installation completed successfully!"
    echo ""
    echo "To run the application:"
    echo "  source venv/bin/activate"
    echo "  python main.py              # GUI mode"
    echo "  python main.py --cli        # CLI mode"
    echo "  python main.py --test       # Run tests"
    echo ""
    echo "To train a custom model:"
    echo "  python train_model.py --data_dir /path/to/training/data"
else
    echo "Installation failed. Please check the error messages above."
    exit 1
fi
