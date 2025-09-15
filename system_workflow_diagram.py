#!/usr/bin/env python3
"""
System Workflow Diagram Generator for Krisp AI Clone
Creates a visual representation of the voice processing pipeline
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np

def create_workflow_diagram():
    """Create a comprehensive workflow diagram"""
    
    # Create figure with high DPI for clarity
    fig, ax = plt.subplots(1, 1, figsize=(16, 12), dpi=300)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Define colors
    colors = {
        'input': '#4CAF50',      # Green
        'processing': '#2196F3',  # Blue
        'neural': '#FF9800',     # Orange
        'output': '#9C27B0',     # Purple
        'hardware': '#F44336',   # Red
        'connection': '#757575'  # Gray
    }
    
    # Title
    ax.text(8, 11.5, 'Krisp AI Clone - Voice Accent Removal Workflow', 
            fontsize=20, fontweight='bold', ha='center')
    ax.text(8, 11, 'Real-time Voice Processing with Apple M1 GPU Acceleration', 
            fontsize=12, ha='center', style='italic')
    
    # === LAYER 1: AUDIO INPUT ===
    # Microphone
    mic_box = FancyBboxPatch((0.5, 9), 2, 1, 
                            boxstyle="round,pad=0.1", 
                            facecolor=colors['input'], alpha=0.8)
    ax.add_patch(mic_box)
    ax.text(1.5, 9.5, '🎤 Microphone\nAudio Input', ha='center', va='center', 
            fontweight='bold', fontsize=10)
    
    # Audio Capture
    capture_box = FancyBboxPatch((4, 9), 2.5, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['processing'], alpha=0.8)
    ax.add_patch(capture_box)
    ax.text(5.25, 9.5, 'Audio Capture\n(PyAudio)\n16kHz, 1024 samples', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # === LAYER 2: BUFFERING ===
    buffer_box = FancyBboxPatch((8, 9), 2.5, 1, 
                              boxstyle="round,pad=0.1", 
                              facecolor=colors['processing'], alpha=0.8)
    ax.add_patch(buffer_box)
    ax.text(9.25, 9.5, 'Audio Buffer\nOverlap-Add\nProcessing', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # === LAYER 3: PREPROCESSING ===
    # Noise Reduction
    noise_box = FancyBboxPatch((1, 7), 2.5, 1, 
                             boxstyle="round,pad=0.1", 
                             facecolor=colors['processing'], alpha=0.8)
    ax.add_patch(noise_box)
    ax.text(2.25, 7.5, 'Noise Reduction\nSpectral Subtraction\nAdaptive Filtering', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # Feature Extraction
    feature_box = FancyBboxPatch((4.5, 7), 3, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['processing'], alpha=0.8)
    ax.add_patch(feature_box)
    ax.text(6, 7.5, 'Feature Extraction\nMFCC + Δ + ΔΔ\nPitch & Prosodic Features', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # === LAYER 4: NEURAL PROCESSING (Apple M1 GPU) ===
    # Apple M1 GPU Box
    gpu_box = FancyBboxPatch((9, 6.5), 4, 2, 
                           boxstyle="round,pad=0.2", 
                           facecolor=colors['hardware'], alpha=0.9)
    ax.add_patch(gpu_box)
    ax.text(11, 7.8, '🚀 Apple M1 GPU (MPS)', ha='center', va='center', 
            fontweight='bold', fontsize=12, color='white')
    ax.text(11, 7.4, 'Metal Performance Shaders', ha='center', va='center', 
            fontsize=10, color='white')
    
    # Neural Network Components inside GPU
    speaker_enc = FancyBboxPatch((9.2, 7), 1.2, 0.6, 
                               boxstyle="round,pad=0.05", 
                               facecolor=colors['neural'], alpha=0.9)
    ax.add_patch(speaker_enc)
    ax.text(9.8, 7.3, 'Speaker\nEncoder', ha='center', va='center', 
            fontsize=8, fontweight='bold')
    
    accent_enc = FancyBboxPatch((10.6, 7), 1.2, 0.6, 
                              boxstyle="round,pad=0.05", 
                              facecolor=colors['neural'], alpha=0.9)
    ax.add_patch(accent_enc)
    ax.text(11.2, 7.3, 'Accent\nEncoder', ha='center', va='center', 
            fontsize=8, fontweight='bold')
    
    decoder = FancyBboxPatch((12, 7), 1.2, 0.6, 
                           boxstyle="round,pad=0.05", 
                           facecolor=colors['neural'], alpha=0.9)
    ax.add_patch(decoder)
    ax.text(12.6, 7.3, 'Voice\nDecoder', ha='center', va='center', 
            fontsize=8, fontweight='bold')
    
    # === LAYER 5: SPECTRAL PROCESSING ===
    # Spectral Analysis
    spectral_box = FancyBboxPatch((1, 5), 3, 1, 
                                boxstyle="round,pad=0.1", 
                                facecolor=colors['processing'], alpha=0.8)
    ax.add_patch(spectral_box)
    ax.text(2.5, 5.5, 'Spectral Analysis\nSTFT → Magnitude + Phase\nFormant Detection', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # Accent Neutralization
    neutralize_box = FancyBboxPatch((5, 5), 3.5, 1, 
                                  boxstyle="round,pad=0.1", 
                                  facecolor=colors['neural'], alpha=0.8)
    ax.add_patch(neutralize_box)
    ax.text(6.75, 5.5, 'Accent Neutralization\nSpectral Smoothing\nPitch Normalization', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # === LAYER 6: AUDIO SYNTHESIS ===
    # Phase Vocoder
    vocoder_box = FancyBboxPatch((10, 5), 3, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['processing'], alpha=0.8)
    ax.add_patch(vocoder_box)
    ax.text(11.5, 5.5, 'Phase Vocoder\nISTFT Reconstruction\nQuality Preservation', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # === LAYER 7: POST-PROCESSING ===
    # Gain Normalization
    gain_box = FancyBboxPatch((2, 3), 2.5, 1, 
                            boxstyle="round,pad=0.1", 
                            facecolor=colors['processing'], alpha=0.8)
    ax.add_patch(gain_box)
    ax.text(3.25, 3.5, 'Gain Normalization\nRMS Leveling\nClipping Prevention', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # Quality Control
    quality_box = FancyBboxPatch((6, 3), 2.5, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['processing'], alpha=0.8)
    ax.add_patch(quality_box)
    ax.text(7.25, 3.5, 'Quality Control\nAudio Level Check\nFallback to Original', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # === LAYER 8: OUTPUT ===
    # Audio Player
    player_box = FancyBboxPatch((10, 3), 2.5, 1, 
                              boxstyle="round,pad=0.1", 
                              facecolor=colors['processing'], alpha=0.8)
    ax.add_patch(player_box)
    ax.text(11.25, 3.5, 'Audio Playback\n(PyAudio)\nReal-time Streaming', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # Speakers/Headphones
    speaker_box = FancyBboxPatch((13.5, 3), 2, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['output'], alpha=0.8)
    ax.add_patch(speaker_box)
    ax.text(14.5, 3.5, '🔊 Speakers\nAccent-Free\nOutput', 
            ha='center', va='center', fontweight='bold', fontsize=10, color='white')
    
    # === CONTROL LAYER ===
    # GUI Control
    gui_box = FancyBboxPatch((0.5, 1), 4, 1, 
                           boxstyle="round,pad=0.1", 
                           facecolor='#607D8B', alpha=0.8)
    ax.add_patch(gui_box)
    ax.text(2.5, 1.5, '🖥️ GUI Control Interface\nDevice Selection • Settings • Monitoring', 
            ha='center', va='center', fontweight='bold', fontsize=10, color='white')
    
    # Performance Monitor
    monitor_box = FancyBboxPatch((5.5, 1), 4, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor='#607D8B', alpha=0.8)
    ax.add_patch(monitor_box)
    ax.text(7.5, 1.5, '📊 Performance Monitor\nLatency • Frame Rate • Audio Levels', 
            ha='center', va='center', fontweight='bold', fontsize=10, color='white')
    
    # Threading
    thread_box = FancyBboxPatch((10.5, 1), 4, 1, 
                              boxstyle="round,pad=0.1", 
                              facecolor='#607D8B', alpha=0.8)
    ax.add_patch(thread_box)
    ax.text(12.5, 1.5, '⚡ Multi-Threading\nCapture • Processing • Playback Threads', 
            ha='center', va='center', fontweight='bold', fontsize=10, color='white')
    
    # === CONNECTIONS/ARROWS ===
    # Main audio flow
    arrows = [
        # Input flow
        ((2.5, 9.5), (4, 9.5)),          # Mic → Capture
        ((6.5, 9.5), (8, 9.5)),          # Capture → Buffer
        ((9.25, 9), (6, 8)),             # Buffer → Features
        
        # Processing flow
        ((2.25, 7), (2.5, 6)),           # Noise → Spectral
        ((6, 7), (6.75, 6)),             # Features → Neutralization
        ((6.75, 6), (9.2, 7.3)),         # To GPU (Speaker Encoder)
        ((11.2, 7), (11.5, 6)),          # GPU → Vocoder
        
        # Output flow
        ((11.5, 5), (11.25, 4)),         # Vocoder → Player
        ((12.5, 3.5), (13.5, 3.5)),      # Player → Speakers
        
        # Quality flow
        ((3.25, 4), (7.25, 4)),          # Gain → Quality
        ((7.25, 4), (11.25, 4)),         # Quality → Player
    ]
    
    for start, end in arrows:
        arrow = ConnectionPatch(start, end, "data", "data",
                              arrowstyle="->", shrinkA=5, shrinkB=5,
                              mutation_scale=20, fc=colors['connection'], 
                              ec=colors['connection'], linewidth=2)
        ax.add_patch(arrow)
    
    # === LEGEND ===
    legend_elements = [
        patches.Patch(color=colors['input'], label='Audio Input'),
        patches.Patch(color=colors['processing'], label='Signal Processing'),
        patches.Patch(color=colors['neural'], label='Neural Networks'),
        patches.Patch(color=colors['hardware'], label='Apple M1 GPU'),
        patches.Patch(color=colors['output'], label='Audio Output'),
        patches.Patch(color='#607D8B', label='System Control')
    ]
    
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98))
    
    # === PERFORMANCE METRICS ===
    metrics_text = """
Key Performance Metrics:
• Latency: < 100ms end-to-end
• Sample Rate: 16kHz mono
• Chunk Size: 1024 samples (64ms)
• GPU Acceleration: 3-5x speedup
• Processing: Real-time (1.0x speed)
    """
    
    ax.text(0.5, 0.3, metrics_text.strip(), fontsize=9, 
            bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    return fig

def create_neural_architecture_diagram():
    """Create a detailed neural network architecture diagram"""
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 10), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(7, 9.5, 'Krisp AI Clone - Neural Network Architecture', 
            fontsize=18, fontweight='bold', ha='center')
    ax.text(7, 9, 'Voice Conversion Model for Accent Neutralization', 
            fontsize=12, ha='center', style='italic')
    
    # Colors
    colors = {
        'input': '#4CAF50',
        'encoder': '#2196F3',
        'embedding': '#FF9800',
        'decoder': '#9C27B0',
        'output': '#F44336'
    }
    
    # Input Features
    input_box = FancyBboxPatch((1, 7), 2, 1.5, 
                             boxstyle="round,pad=0.1", 
                             facecolor=colors['input'], alpha=0.8)
    ax.add_patch(input_box)
    ax.text(2, 7.75, 'Input Features\n(39 dimensions)\nMFCC: 13\nΔ-MFCC: 13\nΔΔ-MFCC: 13', 
            ha='center', va='center', fontweight='bold', fontsize=9, color='white')
    
    # Speaker Encoder
    speaker_enc_layers = [
        (4, 8, 'Linear(39→512)'),
        (4, 7.5, 'ReLU + Dropout'),
        (4, 7, 'Linear(512→256)'),
        (4, 6.5, 'ReLU + Dropout'),
        (4, 6, 'Linear(256→256)'),
        (4, 5.5, 'Tanh')
    ]
    
    for x, y, text in speaker_enc_layers:
        layer_box = FancyBboxPatch((x-0.7, y-0.2), 1.4, 0.4, 
                                 boxstyle="round,pad=0.05", 
                                 facecolor=colors['encoder'], alpha=0.8)
        ax.add_patch(layer_box)
        ax.text(x, y, text, ha='center', va='center', fontsize=8, color='white')
    
    ax.text(4, 8.5, 'Speaker Encoder', ha='center', fontweight='bold', fontsize=11)
    
    # Accent Encoder
    accent_enc_layers = [
        (7, 8, 'Linear(39→256)'),
        (7, 7.5, 'ReLU + Dropout'),
        (7, 7, 'Linear(256→128)'),
        (7, 6.5, 'ReLU + Dropout'),
        (7, 6, 'Linear(128→128)'),
        (7, 5.5, 'Tanh')
    ]
    
    for x, y, text in accent_enc_layers:
        layer_box = FancyBboxPatch((x-0.7, y-0.2), 1.4, 0.4, 
                                 boxstyle="round,pad=0.05", 
                                 facecolor=colors['encoder'], alpha=0.8)
        ax.add_patch(layer_box)
        ax.text(x, y, text, ha='center', va='center', fontsize=8, color='white')
    
    ax.text(7, 8.5, 'Accent Encoder', ha='center', fontweight='bold', fontsize=11)
    
    # Embeddings
    speaker_emb = FancyBboxPatch((3.5, 4), 1, 0.8, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['embedding'], alpha=0.8)
    ax.add_patch(speaker_emb)
    ax.text(4, 4.4, 'Speaker\nEmbedding\n(256D)', ha='center', va='center', 
            fontweight='bold', fontsize=9, color='white')
    
    accent_emb = FancyBboxPatch((6.5, 4), 1, 0.8, 
                              boxstyle="round,pad=0.1", 
                              facecolor=colors['embedding'], alpha=0.8)
    ax.add_patch(accent_emb)
    ax.text(7, 4.4, 'Accent\nEmbedding\n(128D)', ha='center', va='center', 
            fontweight='bold', fontsize=9, color='white')
    
    # Neutral Accent
    neutral_emb = FancyBboxPatch((8.5, 4), 1, 0.8, 
                               boxstyle="round,pad=0.1", 
                               facecolor='#4CAF50', alpha=0.8)
    ax.add_patch(neutral_emb)
    ax.text(9, 4.4, 'Neutral\nAccent\n(128D)', ha='center', va='center', 
            fontweight='bold', fontsize=9, color='white')
    
    # Voice Decoder
    decoder_layers = [
        (11, 5, 'Concatenate(256+128)'),
        (11, 4.5, 'Linear(384→256)'),
        (11, 4, 'ReLU + Dropout'),
        (11, 3.5, 'Linear(256→512)'),
        (11, 3, 'ReLU + Dropout'),
        (11, 2.5, 'Linear(512→256)'),
        (11, 2, 'ReLU'),
        (11, 1.5, 'Linear(256→13)')
    ]
    
    for x, y, text in decoder_layers:
        layer_box = FancyBboxPatch((x-0.8, y-0.2), 1.6, 0.4, 
                                 boxstyle="round,pad=0.05", 
                                 facecolor=colors['decoder'], alpha=0.8)
        ax.add_patch(layer_box)
        ax.text(x, y, text, ha='center', va='center', fontsize=8, color='white')
    
    ax.text(11, 5.5, 'Voice Decoder', ha='center', fontweight='bold', fontsize=11)
    
    # Output
    output_box = FancyBboxPatch((10.5, 0.5), 1, 0.8, 
                              boxstyle="round,pad=0.1", 
                              facecolor=colors['output'], alpha=0.8)
    ax.add_patch(output_box)
    ax.text(11, 0.9, 'Converted\nMFCC\n(13D)', ha='center', va='center', 
            fontweight='bold', fontsize=9, color='white')
    
    # Arrows
    arrows = [
        # Input to encoders
        ((3, 7.75), (3.3, 7.75)),
        ((3, 7.75), (6.3, 7.75)),
        
        # Encoders to embeddings
        ((4, 5.3), (4, 4.8)),
        ((7, 5.3), (7, 4.8)),
        
        # Embeddings to decoder
        ((4.5, 4.4), (10.2, 4.7)),
        ((9, 4.4), (10.2, 4.7)),
        
        # Decoder to output
        ((11, 1.3), (11, 1.3))
    ]
    
    for start, end in arrows:
        arrow = ConnectionPatch(start, end, "data", "data",
                              arrowstyle="->", shrinkA=5, shrinkB=5,
                              mutation_scale=15, fc='black', ec='black')
        ax.add_patch(arrow)
    
    plt.tight_layout()
    return fig

def main():
    """Generate and save workflow diagrams"""
    print("🎨 Generating Krisp AI Clone Workflow Diagrams...")
    
    # Create workflow diagram
    print("📊 Creating system workflow diagram...")
    fig1 = create_workflow_diagram()
    fig1.savefig('/Users/vonuyvico/Desktop/krispclone/workflow_diagram.png', 
                bbox_inches='tight', dpi=300, facecolor='white')
    print("✅ Saved: workflow_diagram.png")
    
    # Create neural architecture diagram  
    print("🧠 Creating neural network architecture diagram...")
    fig2 = create_neural_architecture_diagram()
    fig2.savefig('/Users/vonuyvico/Desktop/krispclone/neural_architecture.png', 
                bbox_inches='tight', dpi=300, facecolor='white')
    print("✅ Saved: neural_architecture.png")
    
    # Show the diagrams
    plt.show()
    
    print("\n🎉 Workflow diagrams generated successfully!")
    print("📁 Files saved in:", "/Users/vonuyvico/Desktop/krispclone/")
    print("   • workflow_diagram.png - Complete system workflow")
    print("   • neural_architecture.png - Neural network details")

if __name__ == "__main__":
    main()
