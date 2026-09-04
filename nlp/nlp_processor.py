import re
import json
import os
import nltk
from nltk.stem.porter import PorterStemmer

# Initialize stemmer
stemmer = PorterStemmer()

def clean_text(text: str) -> str:
    """Lowercase and strip non-alphanumeric characters except spaces."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize(sentence: str) -> list[str]:
    """Tokenize sentence into clean stemmed words."""
    cleaned = clean_text(sentence)
    tokens = cleaned.split()
    return [stemmer.stem(w) for w in tokens if len(w) > 1]

def bag_of_words(tokenized_sentence: list[str], vocabulary: list[str]) -> list[float]:
    """Convert tokenized sentence into a bag-of-words vector (1.0 if token in vocab, else 0.0)."""
    sentence_words = set(tokenized_sentence)
    bag = [1.0 if w in sentence_words else 0.0 for w in vocabulary]
    return bag

class AgriculturalNLPProcessor:
    def __init__(self, intents_filepath: str):
        self.intents_filepath = intents_filepath
        self.intents_data = {}
        self.vocabulary = []
        self.tags = []
        self.patterns_x = []
        self.tags_y = []
        
    def load_intents(self):
        with open(self.intents_filepath, 'r', encoding='utf-8') as f:
            self.intents_data = json.load(f)
            
    def prepare_dataset(self):
        self.load_intents()
        words = []
        tags = []
        xy = []
        
        for intent in self.intents_data.get('intents', []):
            tag = intent['tag']
            if tag not in tags:
                tags.append(tag)
            for pattern in intent['patterns']:
                tokens = tokenize(pattern)
                words.extend(tokens)
                xy.append((tokens, tag))
                
        # Sort and deduplicate vocabulary & tags
        ignore_words = {'?', '!', '.', ',', 'the', 'a', 'an', 'and', 'or', 'in', 'on', 'at', 'is', 'it', 'to', 'of'}
        words = sorted(list(set([w for w in words if w not in ignore_words])))
        tags = sorted(list(set(tags)))
        
        self.vocabulary = words
        self.tags = tags
        
        X = []
        y = []
        for (pattern_tokens, tag) in xy:
            bag = bag_of_words(pattern_tokens, self.vocabulary)
            X.append(bag)
            label = self.tags.index(tag)
            y.append(label)
            
        self.patterns_x = X
        self.tags_y = y
        return self.patterns_x, self.tags_y, self.vocabulary, self.tags
