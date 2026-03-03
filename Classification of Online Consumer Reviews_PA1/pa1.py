#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import zipfile

zip_path = "TM.zip"         
extract_folder = "TM"      
password = b"TM2025"       

os.makedirs(extract_folder, exist_ok=True)

with zipfile.ZipFile(zip_path, "r") as zf: 
    zf.extractall(path=extract_folder, pwd=password)

print("Files extracted to:", extract_folder)


# In[2]:


import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
        
extract_folder = "TM"         
vec_folder = "tfidf_vectors"  
encodings_to_try = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]


def natural_key(s):
    parts = re.split(r'(\d+)', os.path.basename(s))
    return [int(p) if p.isdigit() else p.lower() for p in parts]

txt_paths = []
for root, _, files in os.walk(extract_folder):
    for fname in files:
        if fname.lower().endswith(".txt"):
            txt_paths.append(os.path.join(root, fname))

if not txt_paths:
    raise SystemExit(f"No .txt files found under folder '{extract_folder}'.")

txt_paths = sorted(txt_paths, key=natural_key)
print(f"Found {len(txt_paths)} .txt files (sorted).")

#read file
documents = []
filenames = []
empty_count = 0

for p in txt_paths:
    text = None
    for enc in encodings_to_try:
        try:
            with open(p, "r", encoding=enc) as f:
                text = f.read()
            #success
            break
        except Exception:
            text = None
    if text is None:
        with open(p, "rb") as f:
            text = f.read().decode("utf-8", errors="ignore")
    text = re.sub(r'\s+', ' ', text).strip()
    if not text:
        empty_count += 1
    documents.append(text)
    filenames.append(os.path.basename(p))

print(f"Read {len(documents)} documents. Empty documents: {empty_count}")

def build_and_report(stop_words_setting):
    vec = TfidfVectorizer(lowercase=True, stop_words=stop_words_setting, min_df=1, max_df=0.95)
    X = vec.fit_transform(documents)
    vocab = vec.get_feature_names_out()
    nnz = X.nnz  #number of non-zero entries
    print(f"\nVectorizer(stop_words={stop_words_setting!r}) -> shape={X.shape}, vocab_size={len(vocab)}, nnz={nnz}")
    #show top terms
    if len(vocab) > 0:
        print("Sample terms (first 20):", vocab[:20])
    else:
        print("No terms in vocabulary.")
    return vec, X

vectorizer, tfidf_matrix = build_and_report("english")

if len(vectorizer.get_feature_names_out()) == 0 or tfidf_matrix.nnz == 0:
    print("\nWARNING: english stopwords removed all tokens or produced zero TF-IDF values.")
    print("Retrying with stop_words=None...")
    vectorizer, tfidf_matrix = build_and_report(None)
    if len(vectorizer.get_feature_names_out()) == 0 or tfidf_matrix.nnz == 0:
        raise SystemExit("Even with stop_words=None there is no vocabulary or all-zero TF-IDF — check your documents' content/encoding.")

feature_names = vectorizer.get_feature_names_out()
def top_terms_for_doc(row_sparse, k=8):
    if row_sparse.nnz == 0:
        return []
    row = row_sparse.toarray().flatten()
    idx = np.argsort(row)[-k:][::-1]
    return [(feature_names[i], float(row[i])) for i in idx if row[i] > 0]

print("\nTop terms for first 5 documents (term, tfidf):")
for i in range(min(5, tfidf_matrix.shape[0])):
    print(f"Doc {i+1} ({filenames[i]}):", top_terms_for_doc(tfidf_matrix[i], k=8))

os.makedirs(vec_folder, exist_ok=True)
terms_path = os.path.join(vec_folder, "terms.txt")
with open(terms_path, "w", encoding="utf-8") as f:
    for t in feature_names:
        f.write(t + "\n")
print(f"\nSaved vocabulary (terms) to: {terms_path}  (size = {len(feature_names)})")

for i in range(tfidf_matrix.shape[0]):
    row = tfidf_matrix[i].toarray().flatten()
    out_path = os.path.join(vec_folder, f"{i+1}.vec")
    np.savetxt(out_path, row.reshape(1, -1), fmt="%.12e", delimiter=" ")
print(f"Saved {tfidf_matrix.shape[0]} .vec files to folder: '{vec_folder}'")



# In[3]:


import numpy as np
from numpy.linalg import norm

vec1_path = "tfidf_vectors/1.vec"
vec2_path = "tfidf_vectors/2.vec"

#load vector
v1 = np.loadtxt(vec1_path)
v2 = np.loadtxt(vec2_path)
cos_sim = float(np.dot(v1, v2) / (norm(v1) * norm(v2)))

print(f"Cosine similarity between doc1 and doc2: {cos_sim:.4f}")

