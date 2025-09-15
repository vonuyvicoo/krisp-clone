"""
Training script for the voice conversion model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import json
from typing import List, Tuple, Dict, Any
import librosa
import glob

from voice_conversion import AccentConverter, VoiceConversionLoss
from feature_extraction import FeatureExtractor
from config import *

class VoiceDataset(Dataset):
    """Dataset for voice conversion training"""
    
    def __init__(self, data_dir: str, feature_extractor: FeatureExtractor):
        self.data_dir = data_dir
        self.feature_extractor = feature_extractor
        self.audio_files = self._load_audio_files()
        
    def _load_audio_files(self) -> List[Dict[str, Any]]:
        """Load audio file paths and metadata"""
        audio_files = []
        
        # Look for audio files in subdirectories organized by speaker/accent
        for speaker_dir in glob.glob(os.path.join(self.data_dir, "*/")):
            speaker_name = os.path.basename(speaker_dir.rstrip('/'))
            
            for audio_file in glob.glob(os.path.join(speaker_dir, "*.wav")):
                audio_files.append({
                    'path': audio_file,
                    'speaker': speaker_name,
                    'accent': self._extract_accent_from_filename(audio_file)
                })
        
        return audio_files
    
    def _extract_accent_from_filename(self, filename: str) -> str:
        """Extract accent information from filename"""
        # Assume filename format: speaker_accent_utterance.wav
        basename = os.path.basename(filename)
        parts = basename.split('_')
        if len(parts) >= 2:
            return parts[1]
        return "unknown"
    
    def __len__(self) -> int:
        return len(self.audio_files)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a training sample"""
        file_info = self.audio_files[idx]
        
        # Load audio
        audio, sr = librosa.load(file_info['path'], sr=SAMPLE_RATE)
        
        # Extract features
        features = self.feature_extractor.extract_all_features(audio)
        
        # Combine MFCC, delta, and delta2
        mfcc = features['mfcc']
        delta = features['delta']
        delta2 = features['delta2']
        
        # Ensure all features have the same time dimension
        min_frames = min(mfcc.shape[1], delta.shape[1], delta2.shape[1])
        mfcc = mfcc[:, :min_frames]
        delta = delta[:, :min_frames]
        delta2 = delta2[:, :min_frames]
        
        combined_features = np.vstack([mfcc, delta, delta2])
        
        # For training, we'll use individual frames
        sample_frames = []
        for t in range(min_frames):
            frame_features = combined_features[:, t]
            sample_frames.append(frame_features)
        
        return {
            'features': np.array(sample_frames),  # [num_frames, feature_dim]
            'speaker': file_info['speaker'],
            'accent': file_info['accent'],
            'audio_path': file_info['path']
        }

def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function for variable-length sequences"""
    # Flatten all frames from all samples in the batch
    all_features = []
    all_speakers = []
    all_accents = []
    
    for sample in batch:
        features = sample['features']
        speaker = sample['speaker']
        accent = sample['accent']
        
        for frame in features:
            all_features.append(frame)
            all_speakers.append(speaker)
            all_accents.append(accent)
    
    return {
        'features': torch.FloatTensor(np.array(all_features)),
        'speakers': all_speakers,
        'accents': all_accents
    }

class VoiceConversionTrainer:
    """Trainer for voice conversion model"""
    
    def __init__(self, data_dir: str, model_dir: str = "models/", 
                 device: str = DEVICE):
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.device = torch.device(device)
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
        
        # Initialize components
        self.feature_extractor = FeatureExtractor()
        self.model = AccentConverter().to(self.device)
        self.loss_fn = VoiceConversionLoss()
        
        # Training parameters
        self.learning_rate = 1e-4
        self.batch_size = 32
        self.num_epochs = 100
        self.save_interval = 10
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=30, gamma=0.5)
        
        # Training state
        self.current_epoch = 0
        self.train_losses = []
        self.val_losses = []
        
    def create_data_loaders(self, train_split: float = 0.8) -> Tuple[DataLoader, DataLoader]:
        """Create training and validation data loaders"""
        # Create full dataset
        full_dataset = VoiceDataset(self.data_dir, self.feature_extractor)
        
        # Split into train and validation
        dataset_size = len(full_dataset)
        train_size = int(train_split * dataset_size)
        val_size = dataset_size - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=2
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=2
        )
        
        return train_loader, val_loader
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            features = batch['features'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(features)
            
            # Create target (for self-reconstruction training)
            targets = {
                'target_mfcc': features[:, :N_MFCC],  # Original MFCC
                'speaker_embedding': outputs['speaker_embedding'].detach(),
                'target_accent': self.model.neutral_accent.unsqueeze(0).expand(features.size(0), -1)
            }
            
            # Calculate loss
            losses = self.loss_fn(outputs, targets)
            loss = losses['total_loss']
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                features = batch['features'].to(self.device)
                
                # Forward pass
                outputs = self.model(features)
                
                # Create target
                targets = {
                    'target_mfcc': features[:, :N_MFCC],
                    'speaker_embedding': outputs['speaker_embedding'],
                    'target_accent': self.model.neutral_accent.unsqueeze(0).expand(features.size(0), -1)
                }
                
                # Calculate loss
                losses = self.loss_fn(outputs, targets)
                loss = losses['total_loss']
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def save_checkpoint(self, epoch: int, train_loss: float, val_loss: float):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'config': {
                'learning_rate': self.learning_rate,
                'batch_size': self.batch_size,
                'speaker_embedding_dim': SPEAKER_EMBEDDING_DIM,
                'accent_embedding_dim': ACCENT_EMBEDDING_DIM,
                'n_mfcc': N_MFCC
            }
        }
        
        checkpoint_path = os.path.join(self.model_dir, f"checkpoint_epoch_{epoch}.pth")
        torch.save(checkpoint, checkpoint_path)
        
        # Also save as latest
        latest_path = os.path.join(self.model_dir, "latest_model.pth")
        torch.save(checkpoint, latest_path)
        
        print(f"Saved checkpoint: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self, resume_from: str = None):
        """Main training loop"""
        # Load checkpoint if resuming
        if resume_from:
            self.load_checkpoint(resume_from)
        
        # Create data loaders
        print("Creating data loaders...")
        train_loader, val_loader = self.create_data_loaders()
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        
        # Training loop
        print(f"Starting training from epoch {self.current_epoch + 1}")
        
        for epoch in range(self.current_epoch + 1, self.num_epochs + 1):
            print(f"\nEpoch {epoch}/{self.num_epochs}")
            
            # Train
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate(val_loader)
            self.val_losses.append(val_loss)
            
            # Update learning rate
            self.scheduler.step()
            
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"Learning Rate: {self.scheduler.get_last_lr()[0]:.6f}")
            
            # Save checkpoint
            if epoch % self.save_interval == 0:
                self.save_checkpoint(epoch, train_loss, val_loss)
            
            self.current_epoch = epoch
        
        # Save final model
        self.save_checkpoint(self.num_epochs, self.train_losses[-1], self.val_losses[-1])
        print("Training completed!")

def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train voice conversion model")
    parser.add_argument("--data_dir", type=str, required=True,
                       help="Directory containing training audio files")
    parser.add_argument("--model_dir", type=str, default="models/",
                       help="Directory to save model checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate")
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = VoiceConversionTrainer(args.data_dir, args.model_dir)
    trainer.num_epochs = args.epochs
    trainer.batch_size = args.batch_size
    trainer.learning_rate = args.lr
    
    # Update optimizer with new learning rate
    trainer.optimizer = optim.Adam(trainer.model.parameters(), lr=trainer.learning_rate)
    
    # Start training
    trainer.train(resume_from=args.resume)

if __name__ == "__main__":
    main()
