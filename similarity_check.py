from sentence_transformers import SentenceTransformer, util
import nltk
nltk.download('punkt')
from nltk.tokenize import sent_tokenize
from typing import List, Tuple

# Download Punkt tokenizer for sentence splitting
nltk.download('punkt')
from nltk.tokenize import sent_tokenize

def compare_documents(doc1: str, doc2: str, threshold: float) -> List[Tuple[str, str, float]]:
    # Load pre-trained sentence transformer model
    model = SentenceTransformer('all-MiniLM-L6-v2')  # Small, fast, and effective
    
    # Split documents into sentences
    sentences1 = sent_tokenize(doc1)
    sentences2 = sent_tokenize(doc2)
    
    # Encode all sentences
    embeddings1 = model.encode(sentences1, convert_to_tensor=True)
    embeddings2 = model.encode(sentences2, convert_to_tensor=True)

    # Store results
    similar_pairs = []

    # Compute cosine similarity between all sentence pairs
    for i, emb1 in enumerate(embeddings1):
        for j, emb2 in enumerate(embeddings2):
            score = util.cos_sim(emb1, emb2).item()
            if score >= threshold:
                similar_pairs.append((sentences1[i], sentences2[j], round(score, 2)))

    return similar_pairs


with open("doc1.txt", "r", encoding="utf-8") as file:
    document1 = file.read()

with open("doc2.txt", "r", encoding="utf-8") as file:
    document2 = file.read()

results = compare_documents(document1, document2, threshold=0.70)
print(results)
