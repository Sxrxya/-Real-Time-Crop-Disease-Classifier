import os
import sys
import time
import json
import concurrent.futures
from flask import Flask, request, jsonify, render_template

# Add project root to python path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from model.nlp_classifier import CropDiseasePredictor
from model.image_classifier import LeafImageClassifier

app = Flask(__name__, static_folder='static', template_folder='templates')

# Initialize singletons
predictor = CropDiseasePredictor()
image_classifier = LeafImageClassifier()
start_time = time.time()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health():
    uptime_seconds = time.time() - start_time
    return jsonify({
        "status": "online",
        "service": "AI Agricultural Disease Detection & Vision REST API",
        "version": "2.0.0",
        "uptime_seconds": round(uptime_seconds, 2),
        "models": {
            "nlp_loaded": predictor.loaded,
            "vocabulary_size": len(predictor.vocabulary),
            "intent_classes": len(predictor.tags),
            "vision_backbone": "PyTorch MobileNetV2"
        }
    }), 200

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.get_json(force=True, silent=True)
    if not data or 'message' not in data:
        return jsonify({
            "error": "Bad Request",
            "message": "JSON body with a 'message' field is required."
        }), 400
        
    query = data['message'].strip()
    if not query:
        return jsonify({
            "error": "Empty Query",
            "message": "Message parameter cannot be empty."
        }), 400
        
    start_req = time.time()
    res = predictor.predict(query)
    latency_ms = round((time.time() - start_req) * 1000, 2)
    res['latency_ms'] = latency_ms
    
    return jsonify(res), 200

@app.route('/api/predict-image', methods=['POST'])
def predict_image():
    if 'image' not in request.files and 'file' not in request.files:
        return jsonify({
            "error": "Bad Request",
            "message": "Please attach an image file using multipart/form-data ('image' or 'file' key)."
        }), 400
        
    file = request.files.get('image') or request.files.get('file')
    if file.filename == '':
        return jsonify({
            "error": "No File Selected",
            "message": "No file was selected for upload."
        }), 400
        
    start_req = time.time()
    res = image_classifier.classify_image(file)
    latency_ms = round((time.time() - start_req) * 1000, 2)
    res['latency_ms'] = latency_ms
    
    return jsonify(res), 200

@app.route('/api/diseases', methods=['GET'])
def diseases():
    intents = predictor.intents_dict
    disease_list = []
    
    for tag, info in intents.items():
        if info.get('category') in ['disease', 'nutrient', 'pest']:
            disease_list.append({
                "tag": tag,
                "crop": info.get("crop"),
                "disease_name": info.get("disease_name"),
                "pathogen": info.get("pathogen"),
                "severity": info.get("severity"),
                "symptoms": info.get("symptoms", []),
                "treatment": info.get("treatment", {})
            })
            
    return jsonify({
        "count": len(disease_list),
        "diseases": disease_list
    }), 200

@app.route('/api/intents', methods=['GET'])
def intents():
    with open(os.path.join(os.path.dirname(__file__), 'data', 'crop_intents.json'), 'r', encoding='utf-8') as f:
        data = json.load(f)
    return jsonify(data), 200

@app.route('/api/test-load', methods=['POST'])
def test_load():
    data = request.get_json(force=True, silent=True) or {}
    concurrency = int(data.get('concurrency', 10))
    total_requests = int(data.get('total_requests', 50))
    
    test_queries = [
        "Tomato leaves have concentric rings in brown spots",
        "Potato leaves rotting with black patches and white fuzzy mold",
        "Rice leaves showing diamond shaped spindle lesions",
        "Corn leaves covered in small reddish brown powdery pustules",
        "White powdery dusting coating leaf surface like flour"
    ]
    
    def simulate_request(idx):
        query = test_queries[idx % len(test_queries)]
        t0 = time.time()
        res = predictor.predict(query)
        lat = (time.time() - t0) * 1000
        return lat, res['success']

    start_bench = time.time()
    latencies = []
    successes = 0
    failures = 0
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(simulate_request, i) for i in range(total_requests)]
        for future in concurrent.futures.as_completed(futures):
            try:
                lat, success = future.result()
                latencies.append(lat)
                if success:
                    successes += 1
                else:
                    failures += 1
            except Exception:
                failures += 1
                
    total_time = time.time() - start_bench
    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    p95_latency = float(np.percentile(latencies, 95)) if latencies else 0.0
    throughput = total_requests / total_time if total_time > 0 else 0
    
    return jsonify({
        "status": "completed",
        "concurrency": concurrency,
        "total_requests": total_requests,
        "successes": successes,
        "failures": failures,
        "total_time_seconds": round(total_time, 3),
        "avg_latency_ms": round(avg_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "throughput_req_per_sec": round(throughput, 2)
    }), 200

if __name__ == '__main__':
    import numpy as np
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting AI Crop Disease REST API Server with Vision Support on http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
