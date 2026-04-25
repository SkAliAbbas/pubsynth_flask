from flask import Flask, send_from_directory
import webbrowser
import threading
import time

app = Flask(__name__)

@app.route('/')
def home():
    # Serve index.html when visiting the root
    return send_from_directory('pages', 'index.html')

@app.route('/<path:path>')
def serve_file(path):
    # Serve all other files (css, js, etc.) dynamically
    return send_from_directory('.', path)

def open_browser():
    # Wait a second for the server to start, then open the browser
    time.sleep(1)
    webbrowser.open_new('http://127.0.0.1:5000')

if __name__ == '__main__':
    print("=========================================")
    print("🚀 Starting PubSynth AI Summarizer...")
    print("=========================================")
    # Automatically open the browser
    threading.Thread(target=open_browser).start()
    app.run(host='127.0.0.1', port=5000)
