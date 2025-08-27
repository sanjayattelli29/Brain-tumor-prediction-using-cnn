import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from sklearn.model_selection import train_test_split
import argparse
from collections import Counter
from tqdm import tqdm
import cv2

# Constants
IMG_SIZE = 224
BATCH_SIZE = 16  # Reduced batch size for CPU
EPOCHS = 25  # Increased epochs since we'll use early stopping
NUM_WORKERS = 0  # Set to 0 when running on CPU to avoid issues

class BrainTumorDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def load_data(base_path, tumor_dir="Brain Tumor Data Set"):
    images = []
    labels = []
    
    # Load tumor images (Yes)
    tumor_path = r"D:\Brain tumor\Brain Tumor Data Set\Yes"
    no_tumor_path = r"D:\Brain tumor\Brain Tumor Data Set\No"
    
    if not os.path.exists(tumor_path) or not os.path.exists(no_tumor_path):
        raise ValueError(f"Dataset directories not found. Expected:\n{tumor_path}\n{no_tumor_path}")
    
    # Function to load images from a directory
    def load_from_dir(dir_path, label):
        loaded = []
        for img_name in os.listdir(dir_path):
            if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                try:
                    img_path = os.path.join(dir_path, img_name)
                    img = Image.open(img_path).convert('RGB')
                    img = img.resize((IMG_SIZE, IMG_SIZE))
                    img_array = np.array(img)
                    images.append(img_array)
                    labels.append(label)
                    loaded.append(img_path)
                except Exception as e:
                    print(f"Error loading {img_path}: {str(e)}")
        return loaded
    
    # Load both classes
    tumor_files = load_from_dir(tumor_path, 1)
    no_tumor_files = load_from_dir(no_tumor_path, 0)
    
    # Print dataset statistics
    print(f"\nDataset Statistics:")
    print(f"Total Tumor images: {len(tumor_files)}")
    print(f"Total Non-Tumor images: {len(no_tumor_files)}")
    
    if not images:
        raise ValueError("No valid images found in the dataset directories")
    
    return np.array(images), np.array(labels)

def create_cnn_model(pretrained=True):
    # Load pretrained ResNet50
    model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
    
    # Modify the final layer for binary classification
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, 1),
        nn.Sigmoid()
    )
    
    return model

def setup_transforms():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    try:
        for inputs, labels in tqdm(train_loader, desc='Training'):
            try:
                inputs, labels = inputs.to(device), labels.float().to(device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs.squeeze(), labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                predicted = (outputs.squeeze() > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"WARNING: out of memory error during training")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                else:
                    print(f"ERROR during training: {str(e)}")
                    raise e
    
    except Exception as e:
        print(f"ERROR in training loop: {str(e)}")
        raise e
    
    if total == 0:
        raise RuntimeError("No samples were processed in training epoch")
        
    return running_loss / len(train_loader), correct / total

def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    try:
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc='Validation'):
                try:
                    inputs, labels = inputs.to(device), labels.float().to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs.squeeze(), labels)
                    
                    running_loss += loss.item()
                    predicted = (outputs.squeeze() > 0.5).float()
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                    
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"WARNING: out of memory error during validation")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    else:
                        print(f"ERROR during validation: {str(e)}")
                        raise e
    
    except Exception as e:
        print(f"ERROR in validation loop: {str(e)}")
        raise e
    
    if total == 0:
        raise RuntimeError("No samples were processed in validation")
        
    return running_loss / len(val_loader), correct / total

def main():
    try:
        # Parse command line arguments
        parser = argparse.ArgumentParser(description='Train CNN model for brain tumor detection')
        parser.add_argument('--data-dir', type=str, default="Brain Tumor Data Set",
                           help='Directory containing Yes and No subdirectories')
        parser.add_argument('--output-dir', type=str, default="models",
                           help='Directory to save model and training history')
        parser.add_argument('--resume', action='store_true',
                           help='Resume training from last checkpoint')
        args = parser.parse_args()
    except Exception as e:
        print(f"Error parsing arguments: {str(e)}")
        return
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Set paths
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output_dir)
    os.makedirs(model_dir, exist_ok=True)
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    X, y = load_data(base_path, args.data_dir)
    
    # Split the data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create datasets
    transform = setup_transforms()
    train_dataset = BrainTumorDataset(X_train, y_train, transform=transform)
    val_dataset = BrainTumorDataset(X_val, y_val, transform=transform)
    
    # Calculate class weights for weighted sampling
    class_counts = Counter(y_train)
    weights = [1.0 / class_counts[0], 1.0 / class_counts[1]]
    samples_weights = torch.FloatTensor([weights[label] for label in y_train])
    sampler = torch.utils.data.WeightedRandomSampler(
        samples_weights, len(samples_weights), replacement=True
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        sampler=sampler,  # Use weighted sampler instead of shuffle
        num_workers=NUM_WORKERS,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=False
    )
    
    # Create and setup the model
    print("\nCreating model...")
    model = create_cnn_model(pretrained=True)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.BCELoss()  # No weight parameter here, using sampler instead
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop
    print("\nStarting training...")
    best_val_loss = float('inf')
    early_stopping = EarlyStopping(patience=10)
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
    
    for epoch in range(EPOCHS):
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch+1}/{EPOCHS} - Learning Rate: {current_lr:.6f}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        prev_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        if optimizer.param_groups[0]['lr'] != prev_lr:
            print(f'Learning rate decreased to {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"Saving best model with validation loss: {val_loss:.4f}")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(model_dir, 'cnn_feature_extractor.pth'))
        
        # Early stopping
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break
    
    # Save training history
    history_path = os.path.join(model_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump({k: list(map(float, v)) for k, v in history.items()}, f, indent=4)
    
    print(f"\nTraining completed!")
    print(f"Model saved to: {os.path.join(model_dir, 'cnn_feature_extractor.pth')}")
    print(f"Training history saved to: {history_path}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"\nError during training: {str(e)}")
        import traceback
        traceback.print_exc()
