from flask import Flask, send_from_directory, request, jsonify
import webbrowser
import threading
import time
from ml_engine import summarize, extract_entities, classify_paper, analyze_paper

app = Flask(__name__)

# ============================================
# Static File Routes
# ============================================

@app.route('/')
def home():
    # Serve index.html when visiting the root
    return send_from_directory('pages', 'index.html')

@app.route('/<path:path>')
def serve_file(path):
    # Serve all other files (css, js, etc.) dynamically
    return send_from_directory('.', path)

# ============================================
# ML API Endpoints
# ============================================

@app.route('/api/ml/summarize', methods=['POST'])
def api_summarize():
    """Local abstractive summarization using BART"""
    try:
        data = request.json
        text = data.get('text', '')
        max_length = data.get('max_length', 150)
        min_length = data.get('min_length', 50)
        
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        result = summarize(text, max_length, min_length)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/ml/ner', methods=['POST'])
def api_ner():
    """Named Entity Recognition to extract authors, organizations, etc."""
    try:
        data = request.json
        text = data.get('text', '')
        
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        result = extract_entities(text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/ml/classify', methods=['POST'])
def api_classify():
    """Zero-shot classification to categorize papers"""
    try:
        data = request.json
        text = data.get('text', '')
        labels = data.get('labels')  # Optional custom labels
        
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        result = classify_paper(text, labels)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/ml/analyze', methods=['POST'])
def api_analyze():
    """Full ML pipeline: summarize + NER + classify"""
    try:
        data = request.json
        text = data.get('text', '')
        
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        result = analyze_paper(text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ============================================
# Server Startup
# ============================================

def open_browser():
    # Wait a second for the server to start, then open the browser
    time.sleep(1)
    webbrowser.open_new('http://127.0.0.1:5000')

if __name__ == '__main__':
    print("=========================================")
    print("Starting PubSynth AI Summarizer...")
    print("ML Engine Enabled (BART + spaCy)")
    print("=========================================")
    # Automatically open the browser
    threading.Thread(target=open_browser).start()
    app.run(host='127.0.0.1', port=5000)
