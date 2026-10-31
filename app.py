import os
from flask import Flask, request, jsonify, render_template
from model_utils import load_model, predict

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the model at startup
print("Loading model...")
model = load_model('model')
print("Model loaded successfully.")

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET,PUT,POST,DELETE,OPTIONS'
    return response

@app.errorhandler(404)
def handle_404(e):
    if request.path.startswith('/predict'):
        return jsonify({'error': 'Endpoint not found'}), 404
    return render_template('index.html'), 200

@app.errorhandler(500)
def handle_500(e):
    return jsonify({'error': 'Internal server error'}), 500

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def handle_prediction():
    """Handle image upload and return prediction."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided in the request.'}), 400

    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file.'}), 400
        
    try:
        # Read the image bytes
        image_bytes = file.read()
        
        # Run prediction
        result = predict(model, image_bytes)
        
        return jsonify(result), 200
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return jsonify({'error': 'An error occurred during prediction.'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
