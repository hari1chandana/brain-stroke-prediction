"""
Configuration file for Brain Stroke Prediction System
Contains all constants and configuration parameters
"""

import os

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset paths
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
IMAGE_DIR = os.path.join(DATASET_DIR, 'image')
CLINICAL_DATA_PATH = os.path.join(DATASET_DIR, 'clinical_data.csv')

# Model paths
MODEL_DIR = os.path.join(BASE_DIR, 'models')
CNN_MODEL_PATH = os.path.join(MODEL_DIR, 'cnn_model.h5')
RF_MODEL_PATH = os.path.join(MODEL_DIR, 'random_forest.pkl')
SVM_MODEL_PATH = os.path.join(MODEL_DIR, 'svm.pkl')
LR_MODEL_PATH = os.path.join(MODEL_DIR, 'logistic_regression.pkl')

# Upload configuration
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm'}

# Image preprocessing parameters
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3

# Training parameters
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.0001
VALIDATION_SPLIT = 0.2
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Model comparison parameters
ML_MODELS = ['Random Forest', 'SVM', 'Logistic Regression', 'CNN']

# Treatment database
TREATMENT_DATABASE = {
    'ischemic_stroke': {
        'medications': [
            'Tissue plasminogen activator (tPA)',
            'Antiplatelet drugs (Aspirin, Clopidogrel)',
            'Anticoagulants (Warfarin, Heparin)',
            'Statins for cholesterol management'
        ],
        'emergency_actions': [
            'Call emergency services immediately (911)',
            'Note the time symptoms started',
            'Keep patient calm and comfortable',
            'Do not give food or drink',
            'Position patient on their side if unconscious'
        ],
        'rehabilitation': [
            'Physical therapy for motor skills',
            'Speech therapy if needed',
            'Occupational therapy for daily activities',
            'Cognitive rehabilitation',
            'Regular follow-up with neurologist'
        ],
        'lifestyle_changes': [
            'Quit smoking immediately',
            'Maintain healthy blood pressure (<120/80)',
            'Control diabetes (HbA1c < 7%)',
            'Exercise 30 minutes daily',
            'Mediterranean diet with low sodium',
            'Limit alcohol consumption',
            'Manage stress through meditation/yoga',
            'Regular sleep (7-8 hours)'
        ]
    },
    'hemorrhagic_stroke': {
        'medications': [
            'Blood pressure medications',
            'Drugs to reduce pressure in the brain',
            'Anti-seizure medications',
            'Pain relievers'
        ],
        'emergency_actions': [
            'Call emergency services immediately (911)',
            'Keep patient still and calm',
            'Elevate head slightly (30 degrees)',
            'Do not give aspirin or blood thinners',
            'Monitor breathing and consciousness'
        ],
        'rehabilitation': [
            'Intensive physical therapy',
            'Speech and swallow therapy',
            'Cognitive rehabilitation',
            'Psychological counseling',
            'Long-term neurological monitoring'
        ],
        'lifestyle_changes': [
            'Strict blood pressure control',
            'Avoid blood thinners without doctor approval',
            'No smoking or alcohol',
            'Low-sodium, heart-healthy diet',
            'Stress management',
            'Regular medical check-ups',
            'Avoid activities that increase bleeding risk'
        ]
    }
}

# Cause-specific recommendations
CAUSE_RECOMMENDATIONS = {
    'hypertension': [
        'Monitor blood pressure twice daily',
        'Take prescribed antihypertensive medications',
        'Reduce sodium intake (<2300mg/day)',
        'DASH diet implementation',
        'Regular aerobic exercise',
        'Weight management'
    ],
    'diabetes': [
        'Monitor blood glucose regularly',
        'Take diabetes medications as prescribed',
        'Carbohydrate counting and meal planning',
        'HbA1c testing every 3 months',
        'Foot care and regular check-ups',
        'Maintain healthy weight'
    ],
    'smoking': [
        'Immediate smoking cessation',
        'Nicotine replacement therapy',
        'Join smoking cessation programs',
        'Avoid secondhand smoke',
        'Counseling and support groups',
        'Consider prescription medications (Varenicline, Bupropion)'
    ],
    'heart_disease': [
        'Regular cardiac monitoring',
        'Take prescribed cardiac medications',
        'Control cholesterol levels',
        'Cardiac rehabilitation program',
        'Stress echocardiogram annually',
        'Monitor for arrhythmias'
    ],
    'high_cholesterol': [
        'Statin therapy as prescribed',
        'Low-fat, low-cholesterol diet',
        'Increase soluble fiber intake',
        'Regular lipid panel testing',
        'Omega-3 fatty acid supplementation',
        'Regular exercise (150 min/week)'
    ]
}

# Risk factors and their weights
RISK_FACTORS = {
    'age': {'weight': 0.15, 'threshold': 55},
    'hypertension': {'weight': 0.25, 'threshold': 140},
    'diabetes': {'weight': 0.20, 'threshold': 126},
    'smoking': {'weight': 0.15, 'threshold': 1},
    'heart_disease': {'weight': 0.15, 'threshold': 1},
    'bmi': {'weight': 0.10, 'threshold': 25}
}

# Flask configuration
SECRET_KEY = 'your-secret-key-here-change-in-production'
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

# Create necessary directories
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)