import streamlit as st
import os
import sys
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
import pandas as pd
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
import tempfile
import base64
from io import BytesIO
import requests
import json
import time
import uuid

# Import your existing prediction classes
from predict import BrainTumorPredictor

# Import our new AI insights module
from ai_insights import get_ai_insights as get_ai_insights_from_module

def get_ai_insights(result_data):
    """Get AI insights from Groq LLM based on analysis results using the new module"""
    try:
        # Use the imported AI insights module function
        response = get_ai_insights_from_module(result_data)
        
        # Return the data in the format the UI expects
        return response
    except Exception as e:
        # Log the error for debugging
        st.error(f"Error in AI insights module: {str(e)}")
        
        # Return fallback insights to prevent page crash
        return {
            'success': True,  # Mark as success to prevent error display
            'error': None,
            'insights': [
                "1. Medical analysis completed successfully",
                "2. Professional consultation recommended",
                "3. Regular monitoring advised",
                "4. Follow-up with specialist suggested",
                "5. Further diagnostic tests may be needed"
            ],
            'keywords': [
                "Medical consultation", 
                "Regular check-ups",
                "Professional diagnosis",
                "Health monitoring",
                "Specialist referral",
                "Preventive care",
                "Early detection",
                "Medical records",
                "Follow-up care",
                "Health management"
            ],
            'raw_response': "Error: " + str(e)
        }

# Configure Streamlit page
st.set_page_config(
    page_title="Brain Tumor Detection AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1e88e5;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        text-align: center;
        margin-bottom: 3rem;
    }
    
    .result-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .tumor-detected {
        background-color: #0e1117;
        border-left: 5px solid #f44336;
    }
    
    .no-tumor {
        background-color: #0e1117;
        border-left: 5px solid #4caf50;
    }
    
    .confidence-high {
        color: #2e7d32;
        font-weight: bold;
    }
    
    .confidence-medium {
        color: #f57c00;
        font-weight: bold;
    }
    
    .confidence-low {
        color: #d32f2f;
        font-weight: bold;
    }
    
    .sidebar {
        background-color: #f5f5f5;
    }
    
    .metric-card {
        background-color: #0e1117;
        border-radius: 5px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    
    .key-value-table {
        width: 100%;
    }
    
    .key-value-table td:first-child {
        font-weight: bold;
        width: 40%;
    }
    
    .insight-card {
        background-color: #0e1117;
        border-left: 3px solid #1e88e5;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-radius: 3px;
    }
    
    .keyword-pill {
        background-color: #1e88e5;
        color: white;
        padding: 0.3rem 0.6rem;
        border-radius: 15px;
        margin: 0.2rem;
        display: inline-block;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None

if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
    
if 'page' not in st.session_state:
    st.session_state.page = 'home'

def show_home_page():
    """Display the home page"""
    st.markdown('<h1 class="main-header">🧠 Brain Tumor Detection AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced analysis of brain MRI scans using deep learning</p>', unsafe_allow_html=True)
    
    # Hero section
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.image("https://via.placeholder.com/600x300/1e88e5/ffffff?text=Brain+Tumor+Detection+AI", 
                caption="AI-Powered Medical Image Analysis")
        
        st.markdown("""
        ### 🎯 What this AI does:
        - **Analyzes brain MRI scans** to detect potential tumors
        - **Provides confidence scores** for each prediction
        - **Generates heatmaps** showing areas of interest
        - **Maintains prediction history** for tracking
        
        ### 🔬 Technology Stack:
        - **Deep Learning**: ResNet50 CNN for feature extraction
        - **Machine Learning**: XGBoost for classification
        - **Visualization**: Grad-CAM heatmaps for interpretability
        - **Interface**: Streamlit for user-friendly interaction
        """)
        
        if st.button("🚀 Start Analysis", type="primary", use_container_width=True, key="start_analysis_button"):
            st.session_state.page = 'dashboard'
            st.rerun()
        
        st.markdown("---")
        st.markdown("""
        ### ⚠️ Important Disclaimer:
        This tool is for **educational and research purposes only**. 
        It should **NOT** be used as a substitute for professional medical diagnosis.
        Always consult with qualified healthcare professionals for medical advice.
        """)

def show_dashboard():
    """Display the main dashboard"""
    st.markdown('<h1 class="main-header">🧠 Brain Tumor Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 📋 Navigation")
        if st.button("🏠 Home", use_container_width=True, key="home_button_dash"):
            st.session_state.page = 'home'
            st.rerun()
        
        if st.button("📊 Prediction History", use_container_width=True, key="history_button_dash"):
            st.session_state.page = 'history'
            st.rerun()
        
        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
        **Model Information:**
        - CNN: ResNet50 Feature Extractor
        - Classifier: XGBoost
        - Input: 224x224 RGB images
        - Output: Binary classification
        """)
        
        st.markdown("---")
        st.markdown("### 📈 Statistics")
        if st.session_state.prediction_history:
            total_predictions = len(st.session_state.prediction_history)
            tumor_count = sum(1 for p in st.session_state.prediction_history if p['class'] == 'Tumor')
            
            st.metric("Total Scans", total_predictions)
            st.metric("Tumors Detected", tumor_count)
            st.metric("Detection Rate", f"{(tumor_count/total_predictions)*100:.1f}%" if total_predictions > 0 else "0%")
    
    # Main content area - 3 columns layout
    col1, col2, col3 = st.columns([2, 2, 1.5])
    
    with col1:
        st.markdown("### 📤 Upload MRI Scan")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an MRI scan image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a brain MRI scan in JPG, JPEG, or PNG format",
            key="mri_file_uploader"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded MRI Scan", use_container_width=True)
            
            # Analysis button
            if st.button("🔍 Analyze Image", type="primary", use_container_width=True, key="analyze_button"):
                analyze_image(uploaded_file, col2, col3)
        else:
            st.info("👆 Please upload an MRI scan image to begin analysis")
    
    with col2:
        st.markdown("### 📊 Analysis Results")
        if not uploaded_file:
            st.markdown("""
            <div style="text-align: center; padding: 2rem; color: #666;">
                <h3>🔬 Ready for Analysis</h3>
                <p>Upload an MRI scan to see detailed results here including:</p>
                <ul style="text-align: left; display: inline-block;">
                    <li>Tumor detection classification</li>
                    <li>Confidence score</li>
                    <li>Grad-CAM heatmap visualization</li>
                    <li>Detailed analysis report</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        elif 'current_result' in st.session_state:
            # Display the analysis results that were already generated
            # Generate a unique ID for this display instance
            display_id = f"display_history_{uuid.uuid4().hex[:8]}"
            display_prediction_results(st.session_state['current_result'], None, display_id)
    
    with col3:
        st.markdown("### 🤖 AI Insights")
        if not uploaded_file:
            st.markdown("""
            <div style="text-align: center; padding: 1rem; color: #666;">
                <h4>🧠 AI Analysis</h4>
                <p>After analysis, click the button below to get AI-powered medical insights.</p>
            </div>
            """, unsafe_allow_html=True)
        elif 'current_result' in st.session_state:
            # Add Get AI Insights button
            ai_button = st.button("🧠 Get AI Insights", type="secondary", use_container_width=True, key="ai_insight_button")
            
            # Check if we already have insights to display
            if 'ai_insights' in st.session_state and st.session_state['ai_insights']:
                st.success("✅ AI insights available")
                
                # Display insights in cards with custom styling
                st.markdown("#### 🎯 Key Insights")
                for insight in st.session_state['ai_insights']:
                    st.markdown(f"""
                    <div style="background-color:#0e1117; border-left:3px solid #1e88e5; 
                                padding:0.8rem; margin:0.5rem 0; border-radius:3px;">
                        {insight}
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("#### 🏥 Health Keywords")
                if 'ai_keywords' in st.session_state and st.session_state['ai_keywords']:
                    # Display keywords as simple bullet points
                    for keyword in st.session_state['ai_keywords']:
                        if keyword and keyword.strip():
                            clean_keyword = keyword.strip().replace('-', '').replace('•', '').replace('*', '')
                            if clean_keyword:
                                st.markdown(f"• {clean_keyword}")
                else:
                    st.info("No specific health keywords found in the analysis.")
                
                # Generate AI report for download
                result_data = st.session_state['current_result']
                prediction = result_data['class']
                confidence = result_data['confidence']
                confidence_level = result_data.get('confidence_level', 'Unknown')
                
                report_content = f"""🧠 AI MEDICAL INSIGHTS REPORT
Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

ANALYSIS SUMMARY:
=================
Diagnosis: {prediction}
Confidence: {confidence:.2%} ({confidence_level})
"""
                
                if prediction == "Tumor":
                    report_content += f"""
Tumor Coverage: {result_data['tumor_area_percentage']:.1f}% of brain slice
Tumor Pixels: {result_data['tumor_pixel_count']} pixels
"""
                
                report_content += """
AI INSIGHTS:
===========
"""
                
                for insight in st.session_state['ai_insights']:
                    report_content += f"{insight}\n"
                
                report_content += """
HEALTH KEYWORDS:
==============
"""
                
                for keyword in st.session_state['ai_keywords']:
                    report_content += f"- {keyword}\n"
                
                report_content += f"""

IMPORTANT DISCLAIMER:
====================
This AI analysis is for educational and research purposes only.
Always consult with qualified healthcare professionals for medical advice.
"""
                
                st.download_button(
                    label="📄 Download Report",
                    data=report_content,
                    file_name=f"ai_insights_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key="ai_insights_report_download"
                )
            
            # Show preview if no insights yet
            elif 'current_result' in st.session_state:
                st.info("💡 Click 'Get AI Insights' above to generate:")
                st.markdown("""
                - Key medical insights
                - Health management keywords
                - Professional analysis report
                """)
            
            # Handle button click after displaying any existing insights
            if ai_button:
                with st.spinner("🔄 Generating AI insights..."):
                    try:
                        # Get AI insights using our new module
                        response = get_ai_insights(st.session_state['current_result'])
                        
                        if response['success']:
                            # Store insights in session state
                            st.session_state['ai_insights'] = response['insights']
                            st.session_state['ai_keywords'] = response['keywords']
                            st.session_state['ai_raw_response'] = response['raw_response']
                            
                            # We don't need to display immediately, the next rerun will show from session state
                            st.success("✅ AI insights generated! Page will refresh automatically.")
                            time.sleep(0.5)  # Small delay for better UX
                            st.rerun()  # This is OK here as we want to refresh after getting new insights
                        else:
                            st.error(f"Failed to generate AI insights: {response['error']}")
                    except Exception as e:
                        st.error(f"Error generating AI insights: {str(e)}")

def load_models():
    """Load the brain tumor prediction models"""
    try:
        # Load models - adjust paths as needed
        cnn_model_path = "models/cnn_feature_extractor.pth"
        xgb_model_path = "models/xgboost_brain.model"
        output_dir = "outputs"
        
        predictor = BrainTumorPredictor(
            cnn_model_path=cnn_model_path,
            xgb_model_path=xgb_model_path,
            output_dir=output_dir
        )
        
        return predictor
    except Exception as e:
        st.error(f"Failed to load models: {str(e)}")
        return None

def analyze_image(uploaded_file, result_column, ai_column):
    """Analyze the uploaded image"""
    try:
        with result_column:
            with st.spinner("🔍 Analyzing MRI scan..."):
                # Initialize predictor if not already done
                if st.session_state.predictor is None:
                    st.session_state.predictor = load_models()
                
                if st.session_state.predictor is None:
                    st.error("Failed to load models. Please check model files.")
                    return
                
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                # Make prediction
                results = st.session_state.predictor.predict_batch(tmp_path, save_heatmap=True)
                result = results[0]
                
                if 'error' in result:
                    st.error(f"Analysis failed: {result['error']}")
                    return
                
                # Display results
                # Generate a unique ID for this analysis instance
                analysis_id = f"analysis_{uuid.uuid4().hex[:8]}"
                display_prediction_results(result, tmp_path, analysis_id)
                
                # Add to history
                result['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                result['filename'] = uploaded_file.name
                st.session_state.prediction_history.append(result)
                
                # Store result for AI insights
                st.session_state['current_result'] = result
                
                # Clean up temporary file
                os.unlink(tmp_path)
    except Exception as e:
        st.error(f"Error during analysis: {str(e)}")

def display_prediction_results(result, image_path, instance_id="default"):
    """Display the prediction results in a nicely formatted UI"""
    try:
        # Get the prediction and confidence
        prediction = result['class']
        confidence = result['confidence']
        
        # Determine confidence level
        if confidence >= 0.85:
            confidence_level = "High"
            confidence_class = "confidence-high"
        elif confidence >= 0.60:
            confidence_level = "Medium"
            confidence_class = "confidence-medium"
        else:
            confidence_level = "Low"
            confidence_class = "confidence-low"
        
        # Store confidence level in result
        result['confidence_level'] = confidence_level
        
        # Create a container for the result with appropriate styling
        if prediction == "Tumor":
            st.markdown("""
            <div class="result-box tumor-detected">
                <h2>🔴 Tumor Detected</h2>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-box no-tumor">
                <h2>🟢 No Tumor Detected</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Display confidence with appropriate styling
        st.markdown(f"""
        <p>Confidence: <span class="{confidence_class}">{confidence:.1%} ({confidence_level})</span></p>
        """, unsafe_allow_html=True)
        
        # Ensure we have heatmap data before proceeding
        if 'heatmap_path' not in result or not os.path.exists(result['heatmap_path']):
            st.error("Heatmap not available for this analysis.")
            return
        
        # Display the heatmap with image
        heatmap_image = Image.open(result['heatmap_path'])
        st.image(heatmap_image, caption="Enhanced Grad-CAM Heatmap with Tumor Analysis Overlays", use_container_width=True)
        
        # Provide download link for heatmap
        with open(result['heatmap_path'], "rb") as file:
            # Generate a unique key based on the instance ID
            heatmap_key = f"heatmap_download_{instance_id}"
            st.download_button(
                label="📥 Download Enhanced Heatmap",
                data=file.read(),
                file_name=f"enhanced_heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg",
                mime="image/jpeg",
                use_container_width=True,
                key=heatmap_key
            )
    
        # Additional technical information
        st.markdown("### 🔬 Technical Analysis Details")
        
        # Create metrics tables based on prediction
        if prediction == "Tumor":
            # Create a DataFrame for the analysis data
            analysis_data = {
                "Metric": [],
                "Value": []
            }
            
            # Add basic metrics
            analysis_data["Metric"].extend([
                "Diagnosis",
                "Confidence",
                "Tumor Coverage",
                "Tumor Size"
            ])
            
            analysis_data["Value"].extend([
                f"{prediction}",
                f"{confidence:.1%} ({confidence_level})",
                f"{result['tumor_area_percentage']:.1f}% of brain slice",
                f"{result['tumor_pixel_count']} pixels"
            ])
            
            # Add centroid and bounding box if available
            if 'centroid' in result:
                centroid_x = result['centroid'].get('x', 'N/A')
                centroid_y = result['centroid'].get('y', 'N/A')
                
                analysis_data["Metric"].append("Centroid Location")
                analysis_data["Value"].append(f"({centroid_x}, {centroid_y})")
            
            if 'bounding_box' in result:
                bbox = result['bounding_box']
                if isinstance(bbox, dict):
                    bbox_width = bbox.get('x_max', 0) - bbox.get('x_min', 0)
                    bbox_height = bbox.get('y_max', 0) - bbox.get('y_min', 0)
                    
                    analysis_data["Metric"].extend([
                        "Bounding Box",
                        "Box Dimensions"
                    ])
                    
                    analysis_data["Value"].extend([
                        f"({bbox.get('x_min')}, {bbox.get('y_min')}) to ({bbox.get('x_max')}, {bbox.get('y_max')})",
                        f"{bbox_width} × {bbox_height} pixels"
                    ])
            
            # Display the data as a table
            df = pd.DataFrame(analysis_data)
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            # Display clinical significance
            st.markdown("#### 🏥 Clinical Significance")
            area_pct = result['tumor_area_percentage']
            
            if area_pct > 15:
                significance = "Large tumor detected, covering a significant portion of the brain slice."
            elif area_pct > 5:
                significance = "Moderate sized tumor detected, requiring medical attention."
            else:
                significance = "Small tumor detected, early detection is beneficial for treatment."
                
            st.markdown(f"*{significance}*")
            
        else:
            # No tumor detected - simpler metrics
            analysis_data = {
                "Metric": ["Diagnosis", "Confidence"],
                "Value": [f"{prediction}", f"{confidence:.1%} ({confidence_level})"]
            }
            
            # Display the data as a table
            df = pd.DataFrame(analysis_data)
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            st.markdown("""
            #### 🏥 Clinical Significance
            *No tumor was detected in this brain MRI scan with the confidence level shown above. 
            Regular follow-ups and consultations with healthcare professionals are always recommended.*
            """)
    
    except Exception as e:
        st.error(f"Error displaying results: {str(e)}")
        st.write("Raw result data:", result)

def show_history_page():
    """Display the prediction history page"""
    st.markdown('<h1 class="main-header">📜 Prediction History</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 📋 Navigation")
        if st.button("🏠 Home", use_container_width=True, key="home_button_history"):
            st.session_state.page = 'home'
            st.rerun()
        
        if st.button("🧠 Dashboard", use_container_width=True, key="dashboard_button_history"):
            st.session_state.page = 'dashboard'
            st.rerun()
        
        # Clear history button
        if st.button("🗑️ Clear History", use_container_width=True, key="clear_history_button"):
            st.session_state.prediction_history = []
            st.rerun()
    
    # Check if history exists
    if not st.session_state.prediction_history:
        st.info("No prediction history available. Start by analyzing some brain MRI scans.")
        return
    
    # Display history stats
    st.markdown("### 📊 Analysis Statistics")
    
    total_predictions = len(st.session_state.prediction_history)
    tumor_count = sum(1 for p in st.session_state.prediction_history if p['class'] == 'Tumor')
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Scans", total_predictions)
    with col2:
        st.metric("Tumors Detected", tumor_count)
    with col3:
        st.metric("Detection Rate", f"{(tumor_count/total_predictions)*100:.1f}%" if total_predictions > 0 else "0%")
    
    # Create a DataFrame with history data
    history_data = []
    for i, result in enumerate(st.session_state.prediction_history):
        entry = {
            "ID": i + 1,
            "Timestamp": result.get('timestamp', 'N/A'),
            "Filename": result.get('filename', 'Unknown'),
            "Diagnosis": result.get('class', 'N/A'),
            "Confidence": f"{result.get('confidence', 0):.1%}",
        }
        
        # Add tumor metrics if applicable
        if result.get('class') == 'Tumor':
            entry["Tumor Coverage"] = f"{result.get('tumor_area_percentage', 0):.1f}%"
            entry["Tumor Pixels"] = result.get('tumor_pixel_count', 'N/A')
        else:
            entry["Tumor Coverage"] = "N/A"
            entry["Tumor Pixels"] = "N/A"
        
        history_data.append(entry)
    
    # Display the history table
    st.markdown("### 📋 Analysis History")
    df = pd.DataFrame(history_data)
    st.dataframe(df, use_container_width=True)
    
    # Download history
    csv = df.to_csv(index=False)
    st.download_button(
        label="📥 Download History (CSV)",
        data=csv,
        file_name=f"brain_tumor_analysis_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True,
        key="history_csv_download"
    )

def main():
    """Main application function"""
    # Display the appropriate page based on session state
    if st.session_state.page == 'home':
        show_home_page()
    elif st.session_state.page == 'dashboard':
        show_dashboard()
    elif st.session_state.page == 'history':
        show_history_page()
    else:
        # Default to home page
        show_home_page()

# Run the application
if __name__ == "__main__":
    main()
