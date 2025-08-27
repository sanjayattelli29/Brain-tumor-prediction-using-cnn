import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
from datetime import datetime
import argparse
import pandas as pd
from pathlib import Path
from typing import Union, List, Dict, Tuple
import logging
from PIL import Image
import torchvision.transforms as transforms
import sys

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class GradCAM:
    def __init__(self, model):
        self.model = model
        # Get the feature layers (everything except the final layers)
        # For ResNet, the last conv layer is in layer4
        if hasattr(model, 'layer4'):
            self.target_layer = model.layer4[-1]  # Last residual block of layer4
        else:
            # Fallback for other models
            self.feature_extractor = nn.Sequential(*list(model.children())[:-2])
            self.target_layer = list(self.feature_extractor)[-1]
            
        self.gradients = None
        self.features = None
        
        # Register hooks
        def save_gradient(grad):
            self.gradients = grad.detach()
            
        def save_output(module, input, output):
            self.features = output.detach()
        
        # Register the hooks
        self.target_layer.register_forward_hook(save_output)
        # Use register_full_backward_hook for newer PyTorch versions
        if hasattr(self.target_layer, 'register_full_backward_hook'):
            self.target_layer.register_full_backward_hook(
                lambda module, grad_in, grad_out: save_gradient(grad_out[0])
            )
        else:
            self.target_layer.register_backward_hook(save_gradient)
    
    def generate(self, x):
        # Forward pass
        features = self.model(x)
        
        # Create a fake classifier for backprop
        fake_classifier = nn.Linear(features.size(1), 1).to(x.device)
        output = fake_classifier(features)
        
        # Get the score for the predicted class
        score = output.squeeze()
        
        # Backward pass
        self.model.zero_grad()
        if hasattr(fake_classifier, 'zero_grad'):
            fake_classifier.zero_grad()
        score.backward(retain_graph=True)
        
        # Generate heatmap
        if self.gradients is None:
            print("Warning: No gradients captured. Using uniform weighting.")
            weights = torch.ones(self.features.shape[1], 1, 1) / self.features.shape[1]
            weights = weights.to(x.device)
        else:
            # Average gradients globally
            weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        
        # Weight feature maps
        heatmap = torch.sum(weights * self.features, dim=1).squeeze()
        
        # Apply ReLU and normalize
        heatmap = F.relu(heatmap)
        if torch.max(heatmap) > 0:
            heatmap = heatmap / torch.max(heatmap)
        
        return heatmap.cpu().detach().numpy()

class BrainTumorPredictor:
    def __init__(self, cnn_model_path: str, xgb_model_path: str, output_dir: str = None):
        """
        Initialize the brain tumor predictor with model paths and output directory.
        
        Args:
            cnn_model_path: Path to the saved CNN model
            xgb_model_path: Path to the saved XGBoost model
            output_dir: Directory to save predictions and heatmaps
        """
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        
        try:
            # Load CNN model - create feature extractor
            self.cnn_model = resnet50()
            # Store the original fully connected layer
            self.feature_dim = self.cnn_model.fc.in_features  # This should be 2048 for ResNet50
            
            # For feature extraction we'll replace the final layer with identity
            self.cnn_model.fc = nn.Identity()
            
            # Create classifier separately
            self.classifier = nn.Sequential(
                nn.Linear(self.feature_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(256, 1),
                nn.Sigmoid()
            )
            
            # Load checkpoint with error handling
            try:
                checkpoint = torch.load(cnn_model_path, map_location=self.device)
                # Load the state dict for the whole model
                if 'model_state_dict' in checkpoint:
                    full_state_dict = checkpoint['model_state_dict']
                else:
                    full_state_dict = checkpoint
                
                # Extract feature extractor weights
                feat_extractor_dict = {k: v for k, v in full_state_dict.items() if not k.startswith('fc.')}
                # Load feature extractor weights
                self.cnn_model.load_state_dict(feat_extractor_dict, strict=False)
                
                # Extract classifier weights
                classifier_dict = {}
                for k, v in full_state_dict.items():
                    if k.startswith('fc.'):
                        # Rename from 'fc.0.weight' to '0.weight'
                        new_key = k[3:]  # remove 'fc.'
                        classifier_dict[new_key] = v
                
                # Load classifier weights if they exist
                if classifier_dict:
                    self.classifier.load_state_dict(classifier_dict)
                
                print(f"Model loaded successfully from {cnn_model_path}")
            except KeyError as e:
                print(f"KeyError when loading model: {e}")
                # Try loading as a direct state dict
                checkpoint = torch.load(cnn_model_path, map_location=self.device)
            except Exception as e:
                raise RuntimeError(f"Failed to load CNN model: {str(e)}")
                
            self.cnn_model = self.cnn_model.to(self.device)
            self.classifier = self.classifier.to(self.device)
            self.cnn_model.eval()
            self.classifier.eval()
            
            # Load XGBoost model with error handling
            try:
                if os.path.exists(xgb_model_path):
                    self.xgb_model = joblib.load(xgb_model_path)
                    self.use_xgb = True
                    print(f"XGBoost model loaded successfully from {xgb_model_path}")
                else:
                    print(f"XGBoost model not found at {xgb_model_path}")
                    print("Will use CNN classifier directly instead.")
                    self.use_xgb = False
            except Exception as e:
                print(f"Failed to load XGBoost model: {str(e)}")
                print("Will use CNN classifier directly instead.")
                self.use_xgb = False
            
            # Initialize GradCAM - using base model without the classifier
            self.grad_cam = GradCAM(self.cnn_model)
            
        except Exception as e:
            raise RuntimeError(f"Failed to load models: {str(e)}")
        
        # Set output directory - make sure it's an absolute path
        if output_dir:
            self.output_dir = output_dir
        else:
            # Get the directory of the script
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.output_dir = os.path.join(script_dir, 'outputs')
        
        # Ensure output directories exist
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'heatmaps'), exist_ok=True)
        
        print(f"Output will be saved to: {self.output_dir}")
        
        # Initialize results DataFrame
        self.results_path = os.path.join(self.output_dir, 'prediction_results.csv')
        if not os.path.exists(self.results_path):
            pd.DataFrame(columns=['image_path', 'prediction', 'confidence', 'heatmap_path']).to_csv(
                self.results_path, index=False
            )
        
        # Set up transforms
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        Preprocess image for model input.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image tensor
            
        Raises:
            ValueError: If image cannot be loaded or processed
        """
        try:
            img = Image.open(image_path).convert('RGB')
            img = img.resize((224, 224))
            img_tensor = self.transform(img)
            return img_tensor.unsqueeze(0).to(self.device)
        except Exception as e:
            raise ValueError(f"Error preprocessing image {image_path}: {str(e)}")
    
    def generate_heatmap(self, preprocessed_img):
        """Generate Grad-CAM heatmap for the input image."""
        try:
            return self.grad_cam.generate(preprocessed_img)
        except Exception as e:
            logging.error(f"Failed to generate heatmap: {str(e)}")
            # Return a blank heatmap as fallback
            return np.zeros((7, 7))  # Small size that will be resized
    def predict_batch(self, image_paths: Union[str, List[str]], save_heatmap: bool = True) -> List[Dict]:
        """
        Predict tumor presence in one or multiple images.
        
        Args:
            image_paths: Single image path or list of image paths
            save_heatmap: Whether to generate and save heatmaps
            
        Returns:
            List of prediction results
        """
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        
        results = []
        for image_path in image_paths:
            try:
                result = self._predict_single(image_path, save_heatmap)
                results.append(result)
            except Exception as e:
                logging.error(f"Error processing {image_path}: {str(e)}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def _predict_single(self, image_path: str, save_heatmap: bool = True) -> Dict:
        """
        Predict tumor presence in a single image.
        
        Args:
            image_path: Path to the image file
            save_heatmap: Whether to generate and save heatmap
            
        Returns:
            Dictionary containing prediction results
        """
        # Preprocess image
        preprocessed_img = self.preprocess_image(image_path)
        
        with torch.no_grad():
            # Extract features using CNN
            features = self.cnn_model(preprocessed_img)
            
            if self.use_xgb:
                # Convert tensor features to numpy for XGBoost
                features_np = features.cpu().numpy()
                logging.info(f"Feature shape: {features_np.shape}")
                
                # Make prediction using XGBoost
                prediction = self.xgb_model.predict_proba(features_np)[0]
                predicted_class = "Tumor" if prediction[1] > 0.5 else "No Tumor"
                confidence = prediction[1] if prediction[1] > 0.5 else prediction[0]
            else:
                # Use our own classifier
                output = self.classifier(features)
                pred_value = output.item()
                predicted_class = "Tumor" if pred_value > 0.5 else "No Tumor"
                confidence = pred_value if pred_value > 0.5 else 1 - pred_value
        
        # Generate and save heatmap if requested
        output_path = None
        if save_heatmap:
            try:
                heatmap = self.generate_heatmap(preprocessed_img)
                
                # Load original image for overlay
                img = cv2.imread(image_path)
                if img is None:
                    # Try using PIL if OpenCV fails
                    pil_img = Image.open(image_path).convert("RGB")
                    img = np.array(pil_img)
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                
                img = cv2.resize(img, (224, 224))
                
                # Resize heatmap to match image size
                heatmap = cv2.resize(heatmap, (224, 224))
                
                # Convert heatmap to RGB
                heatmap = np.uint8(255 * heatmap)
                heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            except Exception as e:
                logging.warning(f"Error generating heatmap: {str(e)}. Will continue without heatmap.")
                save_heatmap = False
            
            # Superimpose heatmap on original image
            superimposed = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
            
            # Save the heatmap
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Create output directories if they don't exist
            heatmap_dir = os.path.join(self.output_dir, 'heatmaps')
            os.makedirs(heatmap_dir, exist_ok=True)
            
            output_path = os.path.join(
                heatmap_dir,
                f'heatmap_{os.path.basename(image_path)}_{timestamp}.jpg'
            )
            cv2.imwrite(output_path, superimposed)
            
            # Log prediction
            log_path = os.path.join(self.output_dir, 'prediction_results.csv')
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            
            # Create the CSV file with headers if it doesn't exist
            if not os.path.exists(log_path):
                with open(log_path, 'w') as f:
                    f.write("image_path,predicted_class,confidence,heatmap_path\n")
                
            # Append the prediction
            with open(log_path, 'a') as f:
                f.write(f"{image_path},{predicted_class},{confidence:.4f},{output_path}\n")
        
        result = {
            'class': predicted_class,
            'confidence': confidence,
        }
        
        if save_heatmap and 'output_path' in locals() and output_path:
            result['heatmap_path'] = output_path
            
        return result

def main():
    parser = argparse.ArgumentParser(description='Predict brain tumors from MRI images')
    parser.add_argument('--input-path', type=str,
                       help='Path to image file or directory containing images')
    parser.add_argument('--model-dir', type=str, default='models',
                       help='Directory containing trained models')
    parser.add_argument('--output-dir', type=str, default='outputs',
                       help='Directory to save predictions and heatmaps')
    parser.add_argument('--no-heatmap', action='store_true',
                       help='Disable heatmap generation')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for prediction')
    args = parser.parse_args()
    
    # If no input_path provided, prompt the user for a file path
    if not hasattr(args, 'input_path') or args.input_path is None:
        args.input_path = input("Please enter the path to the image file to test (e.g., D:\\Brain tumor\\Brain Tumor Data Set\\Yes\\Cancer (1).jpg): ")
    
    try:
        # Set paths
        base_path = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_path, args.model_dir)
        output_dir = os.path.join(base_path, args.output_dir)
        os.makedirs(output_dir, exist_ok=True)
        
        cnn_model_path = os.path.join(model_dir, 'cnn_feature_extractor.pth')
        xgb_model_path = os.path.join(model_dir, 'xgboost_brain.model')
        
        # Validate model paths
        model_exists = []
        for path in [cnn_model_path, xgb_model_path]:
            if os.path.exists(path):
                model_exists.append(True)
                logging.info(f"Found model: {path}")
            else:
                model_exists.append(False)
                logging.warning(f"Model not found: {path}")
                
        if not all(model_exists):
            raise ValueError("Some model files not found. Please train the models first.")
        
        # Create predictor
        predictor = BrainTumorPredictor(cnn_model_path, xgb_model_path, output_dir)
        
        # Get list of images to process
        input_path = args.input_path
        if os.path.isfile(input_path):
            image_paths = [input_path]
        else:
            image_paths = [
                os.path.join(input_path, f) for f in os.listdir(input_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            
        if not image_paths:
            raise ValueError("No valid image files found")
        
        # Process images
        logging.info(f"Processing {len(image_paths)} images...")
        results = predictor.predict_batch(image_paths, save_heatmap=not args.no_heatmap)
        
        # Print results summary
        print("\nPrediction Results:")
        print("-" * 80)
        
        tumor_count = sum(1 for r in results if 'class' in r and r['class'] == 'Tumor')
        total_valid = sum(1 for r in results if 'class' in r)
        
        for result in results:
            if 'error' in result:
                print(f"Error processing {result['image_path']}: {result['error']}")
            else:
                print(f"Image: {os.path.basename(result['image_path'])}")
                print(f"Class: {result['class']}")
                print(f"Confidence: {result['confidence']:.2%}")
                if result.get('heatmap_path'):
                    print(f"Heatmap: {os.path.basename(result['heatmap_path'])}")
                print("-" * 80)
        
        print(f"\nSummary:")
        print(f"Total images processed: {len(results)}")
        print(f"Successfully processed: {total_valid}")
        print(f"Failed: {len(results) - total_valid}")
        if total_valid > 0:
            print(f"Tumor detection rate: {tumor_count/total_valid:.1%}")
        
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        raise

def quick_predict(image_path):
    """
    Performs a quick prediction on a single image file path.
    This is a convenience function for direct use.
    
    Args:
        image_path: Path to the image file
    
    Returns:
        None (prints results)
    """
    try:
        # Set paths
        base_path = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_path, 'models')
        output_dir = os.path.join(base_path, 'outputs')
        
        # Make sure output directories exist
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'heatmaps'), exist_ok=True)
        
        cnn_model_path = os.path.join(model_dir, 'cnn_feature_extractor.pth')
        xgb_model_path = os.path.join(model_dir, 'xgboost_brain.model')
        
        # Check if models exist
        if not os.path.exists(cnn_model_path):
            print(f"CNN model not found at {cnn_model_path}")
            return
            
        if not os.path.exists(xgb_model_path):
            print(f"XGBoost model not found at {xgb_model_path}")
            return
        
        # Create predictor
        predictor = BrainTumorPredictor(cnn_model_path, xgb_model_path, output_dir)
        
        # Check if image exists
        if not os.path.exists(image_path):
            print(f"Image file not found: {image_path}")
            return
            
        # Make prediction
        print(f"Analyzing image: {image_path}")
        result = predictor.predict_batch(image_path)[0]
        
        # Print result
        print("\n" + "="*50)
        print("BRAIN TUMOR DETECTION RESULTS")
        print("="*50)
        
        if 'error' in result:
            print(f"Error: {result['error']}")
        else:
            print(f"Diagnosis: {result['class']}")
            print(f"Confidence: {result['confidence']:.2%}")
            if result.get('heatmap_path'):
                print(f"Heatmap saved to: {result['heatmap_path']}")
                print("(The heatmap shows areas that influenced the prediction.)")
            else:
                print("No heatmap was generated.")
        
        print("="*50)
        
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # If a command line argument is provided, use it directly for quick prediction
    if len(sys.argv) == 2 and (sys.argv[1].endswith('.jpg') or sys.argv[1].endswith('.png') or sys.argv[1].endswith('.jpeg')):
        quick_predict(sys.argv[1])
    else:
        main()
