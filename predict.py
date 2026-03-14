"""
Fixed Prediction Module with Proper Preprocessing
"""

import numpy as np
import cv2
from tensorflow import keras
from PIL import Image
import config
import os


class FixedStrokePredictor:
    """
    Fixed predictor with correct preprocessing
    """
    
    def __init__(self):
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load trained CNN model"""
        try:
            self.model = keras.models.load_model(config.CNN_MODEL_PATH)
            print("[✓] CNN model loaded successfully")
            
            # Print model output to verify
            test_input = np.random.randn(1, 224, 224, 3)
            test_output = self.model.predict(test_input, verbose=0)
            print(f"[*] Model test output: {test_output[0][0]:.4f}")
            
        except Exception as e:
            print(f"[✗] Error loading CNN model: {e}")
            self.model = None
    
    def preprocess_image(self, image_path):
        """
        CRITICAL: Preprocessing must match training
        """
        try:
            # Load image
            img = Image.open(image_path)
            
            # Convert to RGB
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize to 224x224 (same as training)
            img = img.resize((224, 224), Image.LANCZOS)
            
            # Convert to array
            img_array = np.array(img, dtype=np.float32)
            
            # CRITICAL: Normalize to [0, 1] (same as training)
            img_array = img_array / 255.0
            
            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)
            
            print(f"[*] Preprocessed image shape: {img_array.shape}")
            print(f"[*] Pixel value range: [{img_array.min():.3f}, {img_array.max():.3f}]")
            
            return img_array
        
        except Exception as e:
            print(f"[✗] Error preprocessing image: {e}")
            return None
    
    def predict(self, image_path, threshold=0.5):
        """
        Predict with adjustable threshold
        """
        if self.model is None:
            return {
                'success': False,
                'error': 'Model not loaded'
            }
        
        # Preprocess
        img_array = self.preprocess_image(image_path)
        
        if img_array is None:
            return {
                'success': False,
                'error': 'Image preprocessing failed'
            }
        
        try:
            # Make prediction
            prediction = self.model.predict(img_array, verbose=0)
            confidence = float(prediction[0][0])
            
            print(f"\n[*] Raw prediction value: {confidence:.4f}")
            print(f"[*] Threshold: {threshold}")
            
            # Determine result based on threshold
            has_stroke = confidence > threshold
            
            if has_stroke:
                result = 'Stroke Detected'
                stroke_probability = confidence * 100
                normal_probability = (1 - confidence) * 100
            else:
                result = 'No Stroke Detected'
                stroke_probability = confidence * 100
                normal_probability = (1 - confidence) * 100
            
            return {
                'success': True,
                'result': result,
                'confidence': confidence,
                'stroke_probability': round(stroke_probability, 2),
                'normal_probability': round(normal_probability, 2),
                'has_stroke': has_stroke,
                'threshold_used': threshold
            }
        
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def predict_with_multiple_thresholds(self, image_path):
        """
        Test different thresholds to find optimal one
        """
        print(f"\n{'='*60}")
        print(f"TESTING MULTIPLE THRESHOLDS")
        print(f"{'='*60}")
        
        img_array = self.preprocess_image(image_path)
        if img_array is None:
            return None
        
        prediction = self.model.predict(img_array, verbose=0)
        confidence = float(prediction[0][0])
        
        print(f"\nRaw prediction: {confidence:.4f}\n")
        
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        
        for threshold in thresholds:
            has_stroke = confidence > threshold
            result = 'STROKE' if has_stroke else 'NORMAL'
            print(f"Threshold {threshold:.1f}: {result:8} (confidence: {confidence:.4f})")
        
        return confidence


def test_predictor():
    """
    Test predictor with sample images
    """
    print("\n" + "="*80)
    print("TESTING FIXED PREDICTOR")
    print("="*80)
    
    predictor = FixedStrokePredictor()
    
    if predictor.model is None:
        print("\n[✗] Model not loaded. Please train the model first.")
        print("Run: python train_cnn_fixed.py")
        return
    
    # Test with sample images (adjust paths and folder names if necessary)
    base = os.path.join('dataset', 'image')
    normal_folder = 'normal'
    if not os.path.isdir(os.path.join(base, normal_folder)):
        normal_folder = 'nostroke'
    test_images = [
        (os.path.join(base, normal_folder, 'normal_001.jpg'), 'Normal'),
        (os.path.join(base, 'stroke', 'stroke_001.jpg'), 'Stroke')
    ]
    
    for img_path, expected in test_images:
        if not os.path.exists(img_path):
            print(f"\n[!] Image not found: {img_path}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Testing: {img_path}")
        print(f"Expected: {expected}")
        print(f"{'='*60}")
        
        # Test with multiple thresholds
        predictor.predict_with_multiple_thresholds(img_path)
        
        # Standard prediction
        result = predictor.predict(img_path, threshold=0.5)
        
        if result['success']:
            print(f"\nFinal Result: {result['result']}")
            print(f"Confidence: {result['confidence']:.4f}")
            print(f"Stroke Probability: {result['stroke_probability']:.2f}%")
            print(f"Normal Probability: {result['normal_probability']:.2f}%")
            
            # Check if correct
            is_correct = (expected == 'Stroke' and result['has_stroke']) or \
                        (expected == 'Normal' and not result['has_stroke'])
            
            if is_correct:
                print("✓ CORRECT PREDICTION")
            else:
                print("✗ INCORRECT PREDICTION")
        else:
            print(f"\n[✗] Error: {result['error']}")


if __name__ == "__main__":
    import os
    test_predictor()