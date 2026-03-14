
/**
 * Brain Stroke Prediction System - Main JavaScript
 * Handles client-side interactions and API calls
 */

// ============================================
// GLOBAL VARIABLES
// ============================================

const API_BASE_URL = '';
let currentPrediction = null;
let currentAnalysis = null;

// ============================================
// UTILITY FUNCTIONS
// ============================================

/**
 * Display toast notification
 */
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    toast.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 1rem 2rem;
        background: ${type === 'success' ? '#4CAF50' : type === 'error' ? '#f44336' : '#2196F3'};
        color: white;
        border-radius: 5px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        z-index: 10000;
        animation: slideIn 0.3s ease;
    `;
    
    document.body.appendChild(toast);
    
    setTimeout(() => {
        toast.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

/**
 * Format number as percentage
 */
function formatPercent(value) {
    return (value * 100).toFixed(2) + '%';
}

/**
 * Validate file type
 */
function isValidImageFile(file) {
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    return validTypes.includes(file.type);
}

/**
 * Validate file size (max 16MB)
 */
function isValidFileSize(file) {
    const maxSize = 16 * 1024 * 1024; // 16MB
    return file.size <= maxSize;
}

// ============================================
// IMAGE UPLOAD FUNCTIONS
// ============================================

/**
 * Handle image file selection
 */
function handleImageSelection(file) {
    if (!file) return false;
    
    if (!isValidImageFile(file)) {
        showToast('Please select a valid image file (JPG, JPEG, PNG)', 'error');
        return false;
    }
    
    if (!isValidFileSize(file)) {
        showToast('File size must be less than 16MB', 'error');
        return false;
    }
    
    return true;
}

/**
 * Preview selected image
 */
function previewImage(file, previewElement) {
    const reader = new FileReader();
    reader.onload = (e) => {
        previewElement.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

// ============================================
// FORM VALIDATION
// ============================================

/**
 * Validate patient form data
 */
function validatePatientForm(formData) {
    const errors = [];
    
    // Required fields
    const requiredFields = ['patientName', 'age', 'gender', 'bmi', 'avg_glucose_level'];
    
    requiredFields.forEach(field => {
        if (!formData[field] || formData[field] === '') {
            errors.push(`${field.replace('_', ' ')} is required`);
        }
    });
    
    // Age validation
    if (formData.age && (formData.age < 1 || formData.age > 120)) {
        errors.push('Age must be between 1 and 120');
    }
    
    // BMI validation
    if (formData.bmi && (formData.bmi < 10 || formData.bmi > 60)) {
        errors.push('BMI must be between 10 and 60');
    }
    
    // Glucose validation
    if (formData.avg_glucose_level && (formData.avg_glucose_level < 50 || formData.avg_glucose_level > 300)) {
        errors.push('Glucose level must be between 50 and 300 mg/dL');
    }
    
    return {
        isValid: errors.length === 0,
        errors: errors
    };
}

// ============================================
// API FUNCTIONS
// ============================================

/**
 * Make API request
 */
async function apiRequest(endpoint, options = {}) {
    try {
        const response = await fetch(`${API_BASE_URL}${endpoint}`, options);
        return await response.json();
    } catch (error) {
        console.error('API Error:', error);
        throw error;
    }
}

/**
 * Upload and predict from image
 */
async function predictFromImage(imageFile) {
    const formData = new FormData();
    formData.append('image', imageFile);
    
    return await apiRequest('/api/predict_image', {
        method: 'POST',
        body: formData
    });
}

/**
 * Predict causes from clinical data
 */
async function predictCauses(patientData) {
    return await apiRequest('/api/predict_cause', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(patientData)
    });
}

/**
 * Get treatment recommendations
 */
async function getTreatmentRecommendations(predictionData, causeData) {
    return await apiRequest('/api/recommend_treatment', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            prediction: predictionData,
            cause_analysis: causeData
        })
    });
}

/**
 * Get model comparison
 */
async function getModelComparison() {
    return await apiRequest('/api/compare_models');
}

/**
 * Generate report
 */
async function generateReport(reportData) {
    return await apiRequest('/api/generate_report', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(reportData)
    });
}

// ============================================
// LOCAL STORAGE FUNCTIONS
// ============================================

/**
 * Save to session storage
 */
function saveToSession(key, data) {
    try {
        sessionStorage.setItem(key, JSON.stringify(data));
        return true;
    } catch (error) {
        console.error('Session storage error:', error);
        return false;
    }
}

/**
 * Load from session storage
 */
function loadFromSession(key) {
    try {
        const data = sessionStorage.getItem(key);
        return data ? JSON.parse(data) : null;
    } catch (error) {
        console.error('Session storage error:', error);
        return null;
    }
}

/**
 * Clear session data
 */
function clearSessionData() {
    sessionStorage.clear();
}

// ============================================
// UI HELPER FUNCTIONS
// ============================================

/**
 * Show loading indicator
 */
function showLoading(element) {
    if (element) {
        element.style.display = 'block';
    }
}

/**
 * Hide loading indicator
 */
function hideLoading(element) {
    if (element) {
        element.style.display = 'none';
    }
}

/**
 * Smooth scroll to element
 */
function scrollToElement(elementId) {
    const element = document.getElementById(elementId);
    if (element) {
        element.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

/**
 * Animate number counter
 */
function animateNumber(element, start, end, duration) {
    let startTimestamp = null;
    const step = (timestamp) => {
        if (!startTimestamp) startTimestamp = timestamp;
        const progress = Math.min((timestamp - startTimestamp) / duration, 1);
        const value = Math.floor(progress * (end - start) + start);
        element.textContent = value;
        if (progress < 1) {
            window.requestAnimationFrame(step);
        }
    };
    window.requestAnimationFrame(step);
}

/**
 * Create progress bar animation
 */
function animateProgressBar(element, targetWidth, duration = 1000) {
    element.style.transition = `width ${duration}ms ease`;
    setTimeout(() => {
        element.style.width = targetWidth + '%';
    }, 100);
}

// ============================================
// EXPORT FUNCTIONS
// ============================================

/**
 * Export data as JSON
 */
function exportAsJSON(data, filename) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    downloadFile(blob, filename);
}

/**
 * Download file
 */
function downloadFile(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

// ============================================
// EVENT LISTENERS
// ============================================

// Page load event
document.addEventListener('DOMContentLoaded', () => {
    console.log('Brain Stroke Prediction System Loaded');
    
    // Add smooth scrolling to all anchor links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({ behavior: 'smooth' });
            }
        });
    });
});

// ============================================
// EXPORT FOR USE IN OTHER SCRIPTS
// ============================================

window.strokePredictionUtils = {
    showToast,
    formatPercent,
    validatePatientForm,
    apiRequest,
    saveToSession,
    loadFromSession,
    clearSessionData,
    showLoading,
    hideLoading,
    scrollToElement,
    animateNumber,
    animateProgressBar,
    exportAsJSON,
    downloadFile
};
