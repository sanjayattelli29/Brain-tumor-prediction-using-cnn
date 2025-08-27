import os
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet50
import xgboost as xgb
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import json
import argparse
from scipy.stats import randint, uniform
from tqdm import tqdm

def extract_features(model, images, device):
    # Create a feature extractor by removing the last layer
    feature_extractor = nn.Sequential(*list(model.children())[:-1])
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()
    
    features = []
    batch_size = 16  # Reduced batch size
    n_samples = len(images)
    
    with torch.no_grad():
        for i in tqdm(range(0, n_samples, batch_size), desc="Extracting features"):
            try:
                batch_images = torch.FloatTensor(images[i:i+batch_size]).to(device)
                batch_features = feature_extractor(batch_images)
                features.append(batch_features.cpu().numpy())
            except RuntimeError as e:
                if "out of memory" in str(e):
                    torch.cuda.empty_cache()
                    # Try again with smaller batch
                    half_batch = batch_size // 2
                    batch_images = torch.FloatTensor(images[i:i+half_batch]).to(device)
                    batch_features = feature_extractor(batch_images)
                    features.append(batch_features.cpu().numpy())
                    # Process second half
                    if i + half_batch < i + batch_size:
                        batch_images = torch.FloatTensor(images[i+half_batch:i+batch_size]).to(device)
                        batch_features = feature_extractor(batch_images)
                        features.append(batch_features.cpu().numpy())
                else:
                    raise e
    
    return np.vstack(features)

def perform_hyperparameter_tuning(X_train, y_train):
    param_dist = {
        'n_estimators': randint(50, 300),
        'max_depth': randint(3, 10),
        'learning_rate': uniform(0.01, 0.3),
        'subsample': uniform(0.6, 0.4),
        'colsample_bytree': uniform(0.6, 0.4),
        'min_child_weight': randint(1, 7)
    }
    
    xgb_base = xgb.XGBClassifier(objective='binary:logistic', random_state=42)
    
    search = RandomizedSearchCV(
        xgb_base,
        param_distributions=param_dist,
        n_iter=20,
        scoring='roc_auc',
        cv=StratifiedKFold(n_splits=5),
        verbose=1,
        random_state=42,
        n_jobs=-1
    )
    
    search.fit(X_train, y_train)
    print("\nBest parameters found:", search.best_params_)
    print("Best ROC-AUC score:", search.best_score_)
    
    return search.best_estimator_

def evaluate_model(model, X_train, X_test, y_train, y_test, output_dir):
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_test_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = {
        'train_accuracy': model.score(X_train, y_train),
        'test_accuracy': model.score(X_test, y_test),
        'roc_auc_score': roc_auc_score(y_test, y_test_prob)
    }
    
    # Generate classification report
    report = classification_report(y_test, y_test_pred, output_dict=True)
    
    # Save evaluation results
    results = {
        'metrics': metrics,
        'classification_report': report,
        'confusion_matrix': confusion_matrix(y_test, y_test_pred).tolist()
    }
    
    results_path = os.path.join(output_dir, 'xgboost_evaluation.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    # Print results
    print("\nModel Evaluation:")
    print(f"Train Accuracy: {metrics['train_accuracy']:.4f}")
    print(f"Test Accuracy: {metrics['test_accuracy']:.4f}")
    print(f"ROC-AUC Score: {metrics['roc_auc_score']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))
    print(f"\nFull evaluation results saved to: {results_path}")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train XGBoost model on CNN features')
    parser.add_argument('--model-dir', type=str, default='models',
                       help='Directory containing CNN model and for saving XGBoost model')
    parser.add_argument('--data-dir', type=str, default="Brain Tumor Data Set",
                       help='Directory containing Yes and No subdirectories')
    args = parser.parse_args()
    
    # Set random seeds
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Set paths
    base_path = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_path, args.model_dir)
    cnn_model_path = os.path.join(model_dir, 'cnn_feature_extractor.pth')
    
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    # Load CNN model
    print("Loading CNN model...")
    model = resnet50()
    model.fc = nn.Sequential(
        nn.Linear(2048, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, 1),
        nn.Sigmoid()
    )
    checkpoint = torch.load(cnn_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Load the same data as in train_cnn.py
    from train_cnn import load_data
    print("Loading and preprocessing data...")
    X, y = load_data(os.path.dirname(base_path), args.data_dir)
    # Convert to PyTorch expected format and normalize
    X = X.transpose(0, 3, 1, 2) / 255.0
    
    # Extract features using CNN
    features_path = os.path.join(model_dir, 'cnn_features.npz')
    if os.path.exists(features_path):
        print("Loading pre-extracted features...")
        data = np.load(features_path)
        features = data['features']
    else:
        print("Extracting features using CNN...")
        features = extract_features(model, X, device)
        np.savez(features_path, features=features, labels=y)
        print(f"Features saved to {features_path}")
    
    # Reshape features if needed
    features = features.reshape(features.shape[0], -1)
    
    # Split the data using stratification
    X_train, X_test, y_train, y_test = train_test_split(
        features, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Perform hyperparameter tuning
    print("\nPerforming hyperparameter tuning...")
    xgb_model = perform_hyperparameter_tuning(X_train, y_train)
    
    # Evaluate the model
    evaluate_model(xgb_model, X_train, X_test, y_train, y_test, model_dir)
    
    # Save the model
    xgb_model_path = os.path.join(model_dir, 'xgboost_brain.model')
    joblib.dump(xgb_model, xgb_model_path)
    print(f"\nXGBoost model saved to {xgb_model_path}")

if __name__ == "__main__":
    main()
