"""
Flask Application - Main Backend Server
Provides REST API endpoints for the stroke prediction system
"""

from flask import Flask, render_template, request, jsonify, send_file
import os
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import pandas as pd

# Import custom modules
from predict_fixed import FixedStrokePredictor
from cause_predictor import CausePredictor
from treatment_engine import TreatmentEngine
from model_comparison import ModelComparison
import config

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = config.SECRET_KEY
app.config['UPLOAD_FOLDER'] = config.UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH

# Initialize predictors
stroke_predictor = FixedStrokePredictor()
cause_predictor = CausePredictor()
treatment_engine = TreatmentEngine()
model_comparator = ModelComparison()


def allowed_file(filename):
    """
    Check if file extension is allowed
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS


# ==================== WEB ROUTES ====================

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')


@app.route('/upload_scan')
def upload_scan():
    """Upload scan page"""
    return render_template('upload_scan.html')


@app.route('/patient_details')
def patient_details():
    """Patient details form page"""
    return render_template('patient_details.html')


@app.route('/result')
def result():
    """Result display page"""
    return render_template('result.html')


@app.route('/cause_analysis')
def cause_analysis():
    """Cause analysis page"""
    return render_template('cause_analysis.html')


@app.route('/treatment')
def treatment():
    """Treatment recommendation page"""
    return render_template('treatment.html')


@app.route('/model_comparison')
def model_comparison():
    """Model comparison dashboard"""
    return render_template('model_comparison.html')


# ==================== API ROUTES ====================

@app.route('/api/predict_image', methods=['POST'])
def api_predict_image():
    """
    Fixed API endpoint with better prediction
    """
    try:
        # Check if image is in request
        if 'image' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No image file provided'
            }), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400
        
        # Check if file is allowed
        if file and allowed_file(file.filename):
            # Secure filename
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{timestamp}_{filename}"
            
            # Save file
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Log upload
            print(f"\n[UPLOAD] File saved: {filename}")
            print(f"[UPLOAD] Path: {filepath}")
            print(f"[UPLOAD] Size: {os.path.getsize(filepath)} bytes")
            
            # Make prediction with fixed predictor
            result = stroke_predictor.predict(filepath, threshold=0.5)
            
            if result['success']:
                result['image_path'] = filepath
                result['filename'] = filename
                
                # Log prediction for debugging
                print(f"\n[PREDICTION] Result: {result['result']}")
                print(f"[PREDICTION] Confidence: {result['confidence']:.4f}")
                print(f"[PREDICTION] Stroke Probability: {result['stroke_probability']:.2f}%")
                print(f"[PREDICTION] Normal Probability: {result['normal_probability']:.2f}%")
                
                return jsonify(result), 200
            else:
                print(f"[ERROR] Prediction failed: {result.get('error', 'Unknown error')}")
                return jsonify(result), 500
        
        return jsonify({
            'success': False,
            'error': 'Invalid file type. Allowed: JPG, JPEG, PNG'
        }), 400
    
    except Exception as e:
        print(f"[EXCEPTION] Error in api_predict_image: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'success': False,
            'error': f'Server error: {str(e)}'
        }), 500


@app.route('/api/predict_cause', methods=['POST'])
def api_predict_cause():
    """
    API endpoint for cause prediction from clinical data
    
    Expected: JSON with patient data
    Returns: JSON with cause analysis and risk assessment
    """
    try:
        # Get patient data
        patient_data = request.get_json()
        
        if not patient_data:
            return jsonify({
                'success': False,
                'error': 'No patient data provided'
            }), 400
        
        print(f"\n[CLINICAL DATA] Received patient data:")
        for key, value in patient_data.items():
            print(f"  - {key}: {value}")
        
        # Predict stroke risk
        prediction = cause_predictor.predict_stroke_risk(
            patient_data, 
            model_type='random_forest'
        )
        
        # Analyze causes
        analysis = cause_predictor.analyze_causes(patient_data)
        
        # Combine results
        result = {
            'success': True,
            'prediction': prediction,
            'cause_analysis': analysis
        }
        
        print(f"\n[CLINICAL PREDICTION] Risk: {prediction.get('stroke_risk', 'N/A')}")
        print(f"[CLINICAL PREDICTION] Probability: {prediction.get('probability', {}).get('stroke', 'N/A')}%")
        print(f"[CAUSE ANALYSIS] Risk Level: {analysis.get('risk_level', 'N/A')}")
        print(f"[CAUSE ANALYSIS] Risk Score: {analysis.get('risk_score', 'N/A')}/100")
        
        return jsonify(result), 200
    
    except Exception as e:
        print(f"[EXCEPTION] Error in api_predict_cause: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/recommend_treatment', methods=['POST'])
def api_recommend_treatment():
    """
    API endpoint for treatment recommendations
    
    Expected: JSON with prediction and cause analysis
    Returns: JSON with comprehensive treatment plan
    """
    try:
        data = request.get_json()
        
        prediction_result = data.get('prediction', {})
        cause_analysis = data.get('cause_analysis', {})
        stroke_type = data.get('stroke_type', 'ischemic_stroke')
        
        print(f"\n[TREATMENT] Generating recommendations...")
        print(f"[TREATMENT] Stroke type: {stroke_type}")
        
        # Generate treatment plan
        treatment_plan = treatment_engine.generate_comprehensive_plan(
            prediction_result,
            cause_analysis,
            stroke_type
        )
        
        # Get emergency protocol
        emergency_protocol = treatment_engine.get_emergency_protocol()
        
        # Get prevention plan
        prevention_plan = treatment_engine.generate_prevention_plan(cause_analysis)
        
        result = {
            'success': True,
            'treatment_plan': treatment_plan,
            'emergency_protocol': emergency_protocol,
            'prevention_plan': prevention_plan
        }
        
        print(f"[TREATMENT] Plan generated successfully")
        print(f"[TREATMENT] Medications: {len(treatment_plan.get('medications', []))}")
        print(f"[TREATMENT] Lifestyle modifications: {len(treatment_plan.get('lifestyle_modifications', []))}")
        
        return jsonify(result), 200
    
    except Exception as e:
        print(f"[EXCEPTION] Error in api_recommend_treatment: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/compare_models', methods=['GET'])
def api_compare_models():
    """
    API endpoint for model comparison
    
    Returns: JSON with model comparison results
    """
    try:
        print(f"\n[MODEL COMPARISON] Generating comparison...")
        
        # Compare models
        comparison_df = model_comparator.compare_all_models()
        
        # Export to JSON
        results = model_comparator.export_results_json()
        
        # Add chart paths
        results['charts'] = {
            'comparison': '/static/model_comparison.png',
            'radar': '/static/radar_comparison.png'
        }
        
        print(f"[MODEL COMPARISON] Comparison generated successfully")
        print(f"[MODEL COMPARISON] Models compared: {len(results.get('models', {}))}")
        
        return jsonify({
            'success': True,
            'results': results
        }), 200
    
    except Exception as e:
        print(f"[EXCEPTION] Error in api_compare_models: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/generate_report', methods=['POST'])
def api_generate_report():
    """
    API endpoint to generate PDF report
    
    Expected: JSON with all analysis data
    Returns: PDF file download link
    """
    try:
        data = request.get_json()
        
        patient_name = data.get('patient_name', 'Anonymous')
        prediction = data.get('prediction', {})
        cause_analysis = data.get('cause_analysis', {})
        treatment_plan = data.get('treatment_plan', {})
        
        print(f"\n[REPORT] Generating report for: {patient_name}")
        
        # Generate report
        report = treatment_engine.format_treatment_report(
            patient_name,
            prediction,
            cause_analysis,
            treatment_plan
        )
        
        # Save to file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filename = f"stroke_report_{patient_name.replace(' ', '_')}_{timestamp}.txt"
        report_path = os.path.join(app.config['UPLOAD_FOLDER'], report_filename)
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"[REPORT] Report generated: {report_filename}")
        print(f"[REPORT] Size: {os.path.getsize(report_path)} bytes")
        
        return jsonify({
            'success': True,
            'report_path': report_path,
            'filename': report_filename,
            'download_url': f'/api/download_report/{report_filename}'
        }), 200
    
    except Exception as e:
        print(f"[EXCEPTION] Error in api_generate_report: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/download_report/<filename>')
def api_download_report(filename):
    """
    Download generated report
    """
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        if not os.path.exists(filepath):
            return jsonify({
                'success': False,
                'error': 'Report file not found'
            }), 404
        
        print(f"[DOWNLOAD] Sending file: {filename}")
        
        return send_file(
            filepath,
            as_attachment=True,
            download_name=filename
        )
    
    except Exception as e:
        print(f"[EXCEPTION] Error in api_download_report: {str(e)}")
        
        return jsonify({
            'success': False,
            'error': str(e)
        }), 404


@app.route('/api/health', methods=['GET'])
def api_health():
    """
    Health check endpoint
    """
    models_status = {
        'cnn': stroke_predictor.model is not None,
        'random_forest': cause_predictor.rf_model is not None,
        'svm': cause_predictor.svm_model is not None,
        'logistic_regression': cause_predictor.lr_model is not None
    }
    
    all_loaded = all(models_status.values())
    
    return jsonify({
        'status': 'healthy' if all_loaded else 'partial',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': models_status,
        'all_models_ready': all_loaded
    }), 200


@app.route('/api/test_prediction', methods=['GET'])
def api_test_prediction():
    """
    Test endpoint to verify prediction is working
    """
    try:
        # Test with dummy data
        import numpy as np
        from PIL import Image
        
        # Create a test image
        test_img = Image.new('RGB', (224, 224), color=(100, 100, 100))
        test_path = os.path.join(app.config['UPLOAD_FOLDER'], 'test_image.jpg')
        test_img.save(test_path)
        
        # Make prediction
        result = stroke_predictor.predict(test_path, threshold=0.5)
        
        # Clean up
        if os.path.exists(test_path):
            os.remove(test_path)
        
        return jsonify({
            'success': True,
            'message': 'Prediction system is working',
            'test_result': result
        }), 200
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ==================== ERROR HANDLERS ====================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    if request.path.startswith('/api/'):
        return jsonify({
            'success': False,
            'error': 'API endpoint not found'
        }), 404
    return render_template('index.html'), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    print(f"[500 ERROR] {error}")
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error"""
    return jsonify({
        'success': False,
        'error': 'File too large. Maximum size is 16MB'
    }), 413


# ==================== STARTUP ====================

def check_requirements():
    """Check if all required folders and files exist"""
    print("\n" + "="*80)
    print("CHECKING SYSTEM REQUIREMENTS")
    print("="*80)
    
    # Check folders
    folders = [
        config.UPLOAD_FOLDER,
        config.MODEL_DIR,
        config.DATASET_DIR
    ]
    
    for folder in folders:
        if os.path.exists(folder):
            print(f"✓ Folder exists: {folder}")
        else:
            print(f"⚠ Creating folder: {folder}")
            os.makedirs(folder, exist_ok=True)
    
    # Check models
    models = [
        ('CNN', config.CNN_MODEL_PATH),
        ('Random Forest', config.RF_MODEL_PATH),
        ('SVM', config.SVM_MODEL_PATH),
        ('Logistic Regression', config.LR_MODEL_PATH),
        ('Scaler', os.path.join(config.MODEL_DIR, 'scaler.pkl')),
        ('Label Encoders', os.path.join(config.MODEL_DIR, 'label_encoders.pkl'))
    ]
    
    print("\nModel Status:")
    missing_models = []
    for name, path in models:
        if os.path.exists(path):
            size = os.path.getsize(path) / (1024*1024)
            print(f"✓ {name:20} - {size:.2f} MB")
        else:
            print(f"✗ {name:20} - NOT FOUND")
            missing_models.append(name)
    
    if missing_models:
        print(f"\n⚠ WARNING: {len(missing_models)} model(s) missing!")
        print("Run training scripts or create sample models:")
        print("  python create_sample_models.py  (quick testing)")
        print("  python train_ml_models.py       (real models)")
        print("  python train_cnn_fixed.py       (real CNN)")
    
    print("="*80)


# ==================== RUN APPLICATION ====================

if __name__ == '__main__':
    # Check requirements
    check_requirements()
    
    # Print startup info
    print("\n" + "="*80)
    print(" "*20 + "BRAIN STROKE PREDICTION SYSTEM")
    print(" "*25 + "Flask Web Server")
    print("="*80)
    
    print(f"\n[*] Upload folder: {config.UPLOAD_FOLDER}")
    print(f"[*] Model directory: {config.MODEL_DIR}")
    print(f"[*] Max upload size: {config.MAX_CONTENT_LENGTH / (1024*1024):.0f} MB")
    
    print(f"\n[*] Server starting...")
    print(f"[*] Access the application at: http://127.0.0.1:5000")
    print(f"[*] API documentation available in README.md")
    
    print("\n" + "="*80)
    print("Press CTRL+C to stop the server")
    print("="*80 + "\n")
    
    # Run application
    app.run(
        debug=True,
        host='0.0.0.0',
        port=5000,
        use_reloader=True
    )