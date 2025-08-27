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
        
        # Initialize results DataFrame with enhanced columns
        self.results_path = os.path.join(self.output_dir, 'detailed_prediction_results.csv')
        if not os.path.exists(self.results_path):
            enhanced_columns = [
                'timestamp', 'image_path', 'predicted_class', 'confidence', 'confidence_level',
                'tumor_area_percentage', 'tumor_pixel_count', 'centroid_x', 'centroid_y',
                'bbox_xmin', 'bbox_ymin', 'bbox_xmax', 'bbox_ymax', 
                'bbox_width', 'bbox_height', 'heatmap_path'
            ]
            pd.DataFrame(columns=enhanced_columns).to_csv(self.results_path, index=False)
        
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
    
    def get_confidence_level(self, confidence: float) -> str:
        """Convert confidence percentage to descriptive label."""
        if confidence >= 0.95:
            return "Very High"
        elif confidence >= 0.80:
            return "High"
        elif confidence >= 0.60:
            return "Medium"
        else:
            return "Low"
    
    def analyze_tumor_region(self, heatmap: np.ndarray, threshold: float = 0.5) -> Dict:
        """
        Analyze tumor region from heatmap to extract detailed information.
        
        Args:
            heatmap: Generated heatmap array
            threshold: Threshold for considering a pixel as part of tumor region
            
        Returns:
            Dictionary containing tumor analysis results
        """
        # Ensure heatmap is normalized
        if np.max(heatmap) > 1:
            heatmap = heatmap / 255.0
        
        # Find tumor region (pixels above threshold)
        tumor_mask = heatmap > threshold
        tumor_pixels = np.sum(tumor_mask)
        total_pixels = heatmap.shape[0] * heatmap.shape[1]
        
        # Calculate tumor area percentage
        tumor_area_percentage = (tumor_pixels / total_pixels) * 100
        
        # Find bounding box and centroid if tumor is detected
        if tumor_pixels > 0:
            y_coords, x_coords = np.where(tumor_mask)
            
            # Bounding box coordinates
            xmin, xmax = int(np.min(x_coords)), int(np.max(x_coords))
            ymin, ymax = int(np.min(y_coords)), int(np.max(y_coords))
            
            # Centroid (center of mass)
            centroid_x = float(np.mean(x_coords))
            centroid_y = float(np.mean(y_coords))
            
            # Bounding box dimensions
            bbox_width = xmax - xmin
            bbox_height = ymax - ymin
            
            analysis = {
                'tumor_area_percentage': round(tumor_area_percentage, 2),
                'tumor_pixel_count': int(tumor_pixels),
                'bounding_box': {
                    'xmin': xmin, 'ymin': ymin,
                    'xmax': xmax, 'ymax': ymax,
                    'width': bbox_width, 'height': bbox_height
                },
                'centroid': {
                    'x': round(centroid_x, 1),
                    'y': round(centroid_y, 1)
                },
                'tumor_detected': True
            }
        else:
            analysis = {
                'tumor_area_percentage': 0.0,
                'tumor_pixel_count': 0,
                'bounding_box': None,
                'centroid': None,
                'tumor_detected': False
            }
        
        return analysis

    def _predict_single(self, image_path: str, save_heatmap: bool = True) -> Dict:
        """
        Predict tumor presence in a single image with detailed analysis.
        
        Args:
            image_path: Path to the image file
            save_heatmap: Whether to generate and save heatmap
            
        Returns:
            Dictionary containing prediction results and detailed tumor analysis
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
        
        # Initialize tumor analysis
        tumor_analysis = None
        heatmap_array = None
        
        # Generate and save heatmap if requested
        output_path = None
        if save_heatmap:
            try:
                heatmap_array = self.generate_heatmap(preprocessed_img)
                
                # Perform detailed tumor analysis if tumor is detected
                if predicted_class == "Tumor":
                    tumor_analysis = self.analyze_tumor_region(heatmap_array)
                
                # Load original image for overlay
                img = cv2.imread(image_path)
                if img is None:
                    # Try using PIL if OpenCV fails
                    pil_img = Image.open(image_path).convert("RGB")
                    img = np.array(pil_img)
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                
                img = cv2.resize(img, (224, 224))
                
                # Resize heatmap to match image size
                heatmap_resized = cv2.resize(heatmap_array, (224, 224))
                
                # Convert heatmap to RGB
                heatmap_colored = np.uint8(255 * heatmap_resized)
                heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
                
                # Superimpose heatmap on original image
                superimposed = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)
                
                # Add bounding box and centroid if tumor is detected
                if tumor_analysis and tumor_analysis['tumor_detected']:
                    bbox = tumor_analysis['bounding_box']
                    centroid = tumor_analysis['centroid']
                    
                    # Draw bounding box (green rectangle)
                    cv2.rectangle(superimposed, 
                                (bbox['xmin'], bbox['ymin']), 
                                (bbox['xmax'], bbox['ymax']), 
                                (0, 255, 0), 2)
                    
                    # Draw centroid (red circle)
                    cv2.circle(superimposed, 
                             (int(centroid['x']), int(centroid['y'])), 
                             3, (0, 0, 255), -1)
                    
                    # Add text overlay with key stats
                    confidence_level = self.get_confidence_level(confidence)
                    stats_text = [
                        f"Diagnosis: {predicted_class}",
                        f"Confidence: {confidence:.1%} ({confidence_level})",
                        f"Area: {tumor_analysis['tumor_area_percentage']:.1f}%",
                        f"Center: ({centroid['x']:.0f}, {centroid['y']:.0f})"
                    ]
                    
                    # Add text to image
                    y_offset = 15
                    for i, text in enumerate(stats_text):
                        cv2.putText(superimposed, text, (5, y_offset + i*15), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                        # Add black outline for better visibility
                        cv2.putText(superimposed, text, (5, y_offset + i*15), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
                        cv2.putText(superimposed, text, (5, y_offset + i*15), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                else:
                    # Add basic text for no tumor cases
                    confidence_level = self.get_confidence_level(confidence)
                    cv2.putText(superimposed, f"{predicted_class} - {confidence:.1%} ({confidence_level})", 
                              (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                    cv2.putText(superimposed, f"{predicted_class} - {confidence:.1%} ({confidence_level})", 
                              (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
            except Exception as e:
                logging.warning(f"Error generating heatmap: {str(e)}. Will continue without heatmap.")
                save_heatmap = False
            
            # Save the enhanced heatmap
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Create output directories if they don't exist
            heatmap_dir = os.path.join(self.output_dir, 'heatmaps')
            os.makedirs(heatmap_dir, exist_ok=True)
            
            output_path = os.path.join(
                heatmap_dir,
                f'enhanced_heatmap_{os.path.basename(image_path)}_{timestamp}.jpg'
            )
            cv2.imwrite(output_path, superimposed)
            
            # Enhanced CSV logging with detailed analysis
            log_path = os.path.join(self.output_dir, 'detailed_prediction_results.csv')
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            
            # Create the CSV file with enhanced headers if it doesn't exist
            if not os.path.exists(log_path):
                headers = [
                    "timestamp", "image_path", "predicted_class", "confidence", "confidence_level",
                    "tumor_area_percentage", "tumor_pixel_count", "centroid_x", "centroid_y",
                    "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax", 
                    "bbox_width", "bbox_height", "heatmap_path"
                ]
                with open(log_path, 'w') as f:
                    f.write(",".join(headers) + "\n")
                
            # Prepare data for CSV
            timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            confidence_level = self.get_confidence_level(confidence)
            
            if tumor_analysis and tumor_analysis['tumor_detected']:
                bbox = tumor_analysis['bounding_box']
                centroid = tumor_analysis['centroid']
                csv_data = [
                    timestamp_str, image_path, predicted_class, f"{confidence:.4f}", confidence_level,
                    f"{tumor_analysis['tumor_area_percentage']:.2f}", str(tumor_analysis['tumor_pixel_count']),
                    f"{centroid['x']:.1f}", f"{centroid['y']:.1f}",
                    str(bbox['xmin']), str(bbox['ymin']), str(bbox['xmax']), str(bbox['ymax']),
                    str(bbox['width']), str(bbox['height']), output_path
                ]
            else:
                csv_data = [
                    timestamp_str, image_path, predicted_class, f"{confidence:.4f}", confidence_level,
                    "0.0", "0", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", output_path
                ]
            
            # Append the prediction
            with open(log_path, 'a') as f:
                f.write(",".join(csv_data) + "\n")
        
        # Prepare comprehensive result dictionary
        result = {
            'class': predicted_class,
            'confidence': confidence,
            'confidence_level': self.get_confidence_level(confidence)
        }
        
        # Add tumor analysis if available
        if tumor_analysis:
            result.update(tumor_analysis)
            
        if save_heatmap and output_path:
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
        print("\nDetailed Prediction Results:")
        print("-" * 80)
        
        tumor_count = sum(1 for r in results if 'class' in r and r['class'] == 'Tumor')
        total_valid = sum(1 for r in results if 'class' in r)
        
        for result in results:
            if 'error' in result:
                print(f"Error processing {result['image_path']}: {result['error']}")
            else:
                print(f"Image: {os.path.basename(result['image_path'])}")
                print(f"Diagnosis: {result['class']}")
                print(f"Confidence: {result['confidence']:.2%} ({result.get('confidence_level', 'Unknown')})")
                
                # Print detailed tumor analysis if available
                if result['class'] == 'Tumor' and result.get('tumor_detected', False):
                    print(f"Estimated tumor coverage: {result['tumor_area_percentage']:.1f}% of brain slice")
                    print(f"Tumor pixels: {result['tumor_pixel_count']:,}")
                    if result.get('centroid'):
                        centroid = result['centroid']
                        print(f"Tumor centroid: ({centroid['x']:.0f}, {centroid['y']:.0f})")
                    if result.get('bounding_box'):
                        bbox = result['bounding_box']
                        print(f"Bounding box: xmin={bbox['xmin']}, ymin={bbox['ymin']}, xmax={bbox['xmax']}, ymax={bbox['ymax']}")
                        print(f"Tumor dimensions: {bbox['width']}x{bbox['height']} pixels")
                
                if result.get('heatmap_path'):
                    print(f"Enhanced heatmap: {os.path.basename(result['heatmap_path'])}")
                print("-" * 80)
        
        print(f"\nSummary:")
        print(f"Total images processed: {len(results)}")
        print(f"Successfully processed: {total_valid}")
        print(f"Failed: {len(results) - total_valid}")
        if total_valid > 0:
            print(f"Tumor detection rate: {tumor_count/total_valid:.1%}")
            
            # Additional statistics for tumor cases
            tumor_results = [r for r in results if r.get('class') == 'Tumor' and r.get('tumor_detected')]
            if tumor_results:
                avg_area = sum(r['tumor_area_percentage'] for r in tumor_results) / len(tumor_results)
                avg_confidence = sum(r['confidence'] for r in tumor_results) / len(tumor_results)
                print(f"Average tumor area: {avg_area:.1f}%")
                print(f"Average tumor confidence: {avg_confidence:.1%}")
                
                # Confidence level distribution
                confidence_levels = {}
                for r in tumor_results:
                    level = r.get('confidence_level', 'Unknown')
                    confidence_levels[level] = confidence_levels.get(level, 0) + 1
                
                print("Confidence level distribution:")
                for level, count in confidence_levels.items():
                    print(f"  {level}: {count} cases")
        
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
        
        # Print enhanced result
        print("\n" + "="*50)
        print("ENHANCED BRAIN TUMOR DETECTION RESULTS")
        print("="*50)
        
        if 'error' in result:
            print(f"Error: {result['error']}")
        else:
            print(f"Diagnosis: {result['class']}")
            confidence_level = result.get('confidence_level', 'Unknown')
            print(f"Confidence: {result['confidence']:.2%} ({confidence_level})")
            
            # Show detailed tumor analysis if tumor is detected
            if result['class'] == 'Tumor' and result.get('tumor_detected', False):
                print(f"Estimated tumor coverage: {result['tumor_area_percentage']:.1f}% of brain slice")
                print(f"Tumor pixels detected: {result['tumor_pixel_count']:,}")
                
                if result.get('centroid'):
                    centroid = result['centroid']
                    print(f"Tumor centroid: ({centroid['x']:.0f}, {centroid['y']:.0f})")
                
                if result.get('bounding_box'):
                    bbox = result['bounding_box']
                    print(f"Bounding box: xmin={bbox['xmin']}, ymin={bbox['ymin']}, xmax={bbox['xmax']}, ymax={bbox['ymax']}")
                    print(f"Tumor dimensions: {bbox['width']}x{bbox['height']} pixels")
                    
                    # Calculate some additional metrics
                    aspect_ratio = bbox['width'] / bbox['height'] if bbox['height'] > 0 else 0
                    print(f"Tumor aspect ratio: {aspect_ratio:.2f}")
                    
                    # Tumor position description
                    center_x, center_y = result['centroid']['x'], result['centroid']['y']
                    position_desc = []
                    if center_y < 75:
                        position_desc.append("upper")
                    elif center_y > 149:
                        position_desc.append("lower")
                    else:
                        position_desc.append("middle")
                        
                    if center_x < 75:
                        position_desc.append("left")
                    elif center_x > 149:
                        position_desc.append("right")
                    else:
                        position_desc.append("center")
                    
                    print(f"Tumor location: {' '.join(position_desc)} region of brain slice")
                
                # Risk assessment based on size and confidence
                risk_level = "Unknown"
                area_pct = result['tumor_area_percentage']
                confidence = result['confidence']
                
                if area_pct > 15 and confidence > 0.9:
                    risk_level = "High concern - Large tumor with high confidence"
                elif area_pct > 10 and confidence > 0.8:
                    risk_level = "Moderate concern - Medium-sized tumor"
                elif area_pct > 5 and confidence > 0.7:
                    risk_level = "Low-moderate concern - Small tumor detected"
                elif area_pct <= 5:
                    risk_level = "Low concern - Very small abnormality detected"
                else:
                    risk_level = "Further review recommended - Uncertain findings"
                
                print(f"Assessment: {risk_level}")
                
            else:
                print("No significant tumor regions detected in this brain slice.")
                if result['class'] == 'No Tumor':
                    print("This appears to be a healthy brain scan.")
            
            if result.get('heatmap_path'):
                print(f"\nEnhanced heatmap saved to: {result['heatmap_path']}")
                print("(The heatmap shows areas that influenced the prediction with")
                print(" bounding box and centroid overlays for detected tumors.)")
            else:
                print("No heatmap was generated.")
                
            print("\nNote: This is an AI-assisted analysis. Please consult with")
            print("medical professionals for proper diagnosis and treatment.")
        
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
