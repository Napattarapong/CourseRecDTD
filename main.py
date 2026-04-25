import re
from collections import Counter
from lekcut import word_tokenize
from pythainlp.corpus import thai_stopwords

class TechnicalPreprocessor:
    def __init__(self, all_syllabuses, threshold=0.25):
        self.static_stopwords = set(thai_stopwords())
        self.gpu_providers = ['DmlExecutionProvider', 'CPUExecutionProvider']
        self.dynamic_stopwords = self._generate_dynamic_stopwords(all_syllabuses, threshold)

    def _generate_dynamic_stopwords(self, texts, threshold):
        doc_count = len(texts)
        word_occurrence = Counter()
        for text in texts:
            words = set(word_tokenize(text, providers=self.gpu_providers))
            for word in words: word_occurrence[word] += 1
        return {w for w, c in word_occurrence.items() if (c / doc_count) > threshold}

    def clean(self, text):
        text = re.sub(r'\b[A-Z]{2,4}\b|\d+|[^\w\s]', ' ', text)
        tokens = word_tokenize(text, providers=self.gpu_providers)
        cleaned = [w for w in tokens if w not in self.static_stopwords and w not in self.dynamic_stopwords and len(w.strip()) > 1]
        return " ".join(cleaned)