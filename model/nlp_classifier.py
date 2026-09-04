import os
import sys
import json
import pickle
import numpy as np

# Ensure project root is in python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nlp.nlp_processor import tokenize, bag_of_words

class CropDiseasePredictor:
    def __init__(self):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = os.path.join(self.base_dir, 'model', 'crop_disease_model.pkl')
        self.vocab_path = os.path.join(self.base_dir, 'model', 'vocabulary.json')
        self.tags_path = os.path.join(self.base_dir, 'model', 'tags.json')
        self.intents_path = os.path.join(self.base_dir, 'data', 'crop_intents.json')
        
        self.model = None
        self.vocabulary = []
        self.tags = []
        self.intents_dict = {}
        self.loaded = False
        
        self.load_artifacts()
        
    def load_artifacts(self):
        if not (os.path.exists(self.model_path) and os.path.exists(self.vocab_path) and os.path.exists(self.tags_path)):
            print("Model artifacts missing. Training model automatically...")
            from model.train_classifier import train
            train()
            
        with open(self.model_path, 'rb') as f:
            self.model = pickle.load(f)
            
        with open(self.vocab_path, 'r', encoding='utf-8') as f:
            self.vocabulary = json.load(f)
            
        with open(self.tags_path, 'r', encoding='utf-8') as f:
            self.tags = json.load(f)
            
        with open(self.intents_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for item in data.get('intents', []):
                self.intents_dict[item['tag']] = item
                
        self.loaded = True
        print(f"CropDiseasePredictor loaded successfully with {len(self.vocabulary)} vocabulary items and {len(self.tags)} tags.")
        
    def predict(self, user_text: str, confidence_threshold: float = 0.45):
        if not self.loaded:
            self.load_artifacts()
            
        tokens = tokenize(user_text)
        if not tokens:
            return {
                "success": False,
                "query": user_text,
                "confidence": 0.0,
                "intent": "unknown",
                "response": "I didn't capture any symptom keywords in your message. Please describe what you see on your plant leaves, stems, or crop (e.g. 'tomato leaves have dark spots with yellow circles').",
                "disease": None
            }
            
        bow = bag_of_words(tokens, self.vocabulary)
        bow_arr = np.array([bow])
        
        probabilities = self.model.predict_proba(bow_arr)[0]
        max_idx = np.argmax(probabilities)
        confidence = float(probabilities[max_idx])
        predicted_tag = self.tags[max_idx]
        
        intent_info = self.intents_dict.get(predicted_tag, {})
        
        # Check if confidence threshold is met
        if confidence < confidence_threshold:
            return {
                "success": True,
                "query": user_text,
                "confidence": round(confidence * 100, 2),
                "intent": "fallback",
                "matched_tag": predicted_tag,
                "response": "I am not completely certain based on your description. Could you provide more details such as the specific crop name (e.g. Tomato, Potato, Corn, Rice), leaf color, spot pattern, or stem condition?",
                "disease": None,
                "suggestions": [
                    "Tomato leaves have concentric rings in brown dark spots target pattern",
                    "Rice leaves showing diamond shaped spindle lesions with gray centers",
                    "Corn leaves covered in small reddish brown powdery pustules",
                    "Older lower leaves turning pale yellow while top leaves remain green"
                ]
            }
            
        response_text = intent_info.get("responses", ["Information available for this intent."])[0]
        
        return {
            "success": True,
            "query": user_text,
            "confidence": round(confidence * 100, 2),
            "intent": predicted_tag,
            "category": intent_info.get("category", "general"),
            "response": response_text,
            "disease": {
                "crop": intent_info.get("crop"),
                "disease_name": intent_info.get("disease_name"),
                "pathogen": intent_info.get("pathogen"),
                "severity": intent_info.get("severity"),
                "symptoms": intent_info.get("symptoms", []),
                "treatment": intent_info.get("treatment", {})
            } if intent_info.get("category") in ["disease", "nutrient", "pest"] else None
        }

if __name__ == '__main__':
    predictor = CropDiseasePredictor()
    res = predictor.predict("Tomato leaves have concentric rings in brown spots")
    print(json.dumps(res, indent=2))
