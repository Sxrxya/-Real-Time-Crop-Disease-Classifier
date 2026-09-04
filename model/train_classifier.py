import os
import sys
import json
import pickle
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report

# Ensure project root is in python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nlp.nlp_processor import AgriculturalNLPProcessor

def train():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    intents_path = os.path.join(base_dir, 'data', 'crop_intents.json')
    model_dir = os.path.join(base_dir, 'model')
    os.makedirs(model_dir, exist_ok=True)
    
    print("Loading crop intents and preparing NLP features...")
    nlp = AgriculturalNLPProcessor(intents_path)
    X, y, vocabulary, tags = nlp.prepare_dataset()
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"Dataset summary: {len(X)} samples, {len(vocabulary)} vocabulary size, {len(tags)} intent classes.")
    
    # Define Neural Network (Multi-Layer Perceptron classifier)
    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42,
        early_stopping=False
    )
    
    print("Training intent classification neural network model...")
    clf.fit(X, y)
    
    train_acc = clf.score(X, y)
    print(f"Model Training Accuracy: {train_acc * 100:.2f}%")
    
    # Save model artifacts
    model_file = os.path.join(model_dir, 'crop_disease_model.pkl')
    vocab_file = os.path.join(model_dir, 'vocabulary.json')
    tags_file = os.path.join(model_dir, 'tags.json')
    
    with open(model_file, 'wb') as f:
        pickle.dump(clf, f)
        
    with open(vocab_file, 'w', encoding='utf-8') as f:
        json.dump(vocabulary, f, indent=2)
        
    with open(tags_file, 'w', encoding='utf-8') as f:
        json.dump(tags, f, indent=2)
        
    print(f"Artifacts successfully saved to {model_dir}:")
    print(f" - Model: {model_file}")
    print(f" - Vocabulary ({len(vocabulary)} words): {vocab_file}")
    print(f" - Tags ({len(tags)} classes): {tags_file}")
    
    return train_acc

if __name__ == '__main__':
    train()
