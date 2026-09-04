# Master System Prompt: AI-Based Agricultural Disease Detection Chatbot

> **Usage Note**: Copy and paste the prompt block below into any AI LLM (such as Gemini, GPT-4, or Antigravity Agent) to generate this exact project architecture or recreate it in another repository.

---

```markdown
Role: Senior AI Engineer & Full-Stack Developer

Task: Build a production-ready "AI-Based Agricultural Disease Detection Chatbot" using Python, TensorFlow/Keras or Scikit-Learn NLP, Flask REST API, multi-threaded concurrent load testing, and an interactive dark-mode glassmorphism Web UI.

### System Architecture & Technical Specifications:

1. **Intents Dataset (`data/crop_intents.json`)**:
   - Create a JSON dataset with intent tags for crop diseases (Tomato Early Blight, Tomato Late Blight, Potato Late Blight, Corn Common Rust, Rice Blast, Powdery Mildew, Cotton Leaf Curl, Apple Scab, Nitrogen Deficiency, Aphid Infestations, Greetings/Goodbye).
   - Each intent must contain: `tag`, `patterns` (free-text symptom descriptions), `responses`, `crop`, `disease_name`, `pathogen`, `severity`, `symptoms`, and structured `treatment` object with `organic`, `chemical`, and `prevention` lists.

2. **NLP Engine (`nlp/nlp_processor.py`)**:
   - Implement text cleaning, lowercasing, punctuation removal, and Porter Stemming (using NLTK).
   - Build vocabulary index and generate Bag-of-Words (BoW) feature vectors.

3. **Classification Model (`model/train_classifier.py` & `model/nlp_classifier.py`)**:
   - Train a Multi-Layer Perceptron (MLP) neural network model to classify input text into intent tags.
   - Save model artifacts (`crop_disease_model.pkl`, `vocabulary.json`, `tags.json`).
   - Implement a fallback mechanism: if confidence score < 45%, return clarifying questions and symptom suggestions.

4. **Flask REST API Service (`app.py`)**:
   - Implement endpoints:
     - `POST /api/chat`: Receives `{"message": "symptom description"}` and returns intent, confidence score, treatment plan, and latency in milliseconds.
     - `GET /api/diseases`: Catalog listing of all supported crops & diseases.
     - `GET /api/health`: Uptime and model healthcheck.
     - `POST /api/test-load`: Internal benchmarker for multi-threaded requests.
     - `GET /`: Serves the web interface.

5. **Concurrent Load Tester (`load_test.py`)**:
   - Multi-threaded Python script (`concurrent.futures.ThreadPoolExecutor`) simulating 10, 50, and 100 concurrent requests.
   - Outputs total duration, throughput (req/sec), average latency, P95 latency, and success/failure counts.

6. **Web Interface (`templates/index.html`, `static/css/style.css`, `static/js/main.js`)**:
   - Modern dark theme with emerald green accents, glassmorphism cards, live status indicator.
   - Features: Chatbot window with quick symptom chips, disease directory browser, and interactive API load tester panel.
```

---

## Quick Prompt Customization Examples

### Adding a New Crop Disease
To add a new crop disease (e.g. *Banana Xanthomonas Wilt*), append to `data/crop_intents.json`:
```json
{
  "tag": "banana_xanthomonas_wilt",
  "patterns": [
    "Banana leaves wilting and turning dull yellow with brown margins",
    "Bacterial ooze from cut banana pseudostem with yellow leaf decay"
  ],
  "responses": [
    "The plant symptoms indicate **Banana Xanthomonas Wilt (BXW)**."
  ],
  "category": "disease",
  "crop": "Banana",
  "disease_name": "Banana Xanthomonas Wilt",
  "pathogen": "Xanthomonas vasicola pv. musacearum (Bacteria)",
  "severity": "High",
  "symptoms": ["Yellowing and wilting of leaves", "Bacterial fluid ooze from stem", "Fruit premature ripening and internal rotting"],
  "treatment": {
    "organic": ["Remove male bud early using a wooden fork", "Disinfect harvesting tools with bleach"],
    "chemical": ["Apply copper hydroxide bactericide sprays"],
    "prevention": ["Use disease-free tissue culture plantlets"]
  }
}
```
Then re-run `python model/train_classifier.py` to retrain the model.
