#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import zipfile
import numpy as np
import torch
import pandas as pd
from transformers import BertTokenizer, BertModel
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import precision_recall_fscore_support


zip_path = "TM.zip"
password = b"TM2025"

with zipfile.ZipFile(zip_path, "r") as zf:
    top_folder = zf.namelist()[0].split("/")[0]
    zf.extractall(pwd=password)

print("Extracted folder:", top_folder)

docs_dir = top_folder
training_file = "training.txt"

docs = {}
for fname in os.listdir(docs_dir):
    if fname.endswith(".txt"):
        doc_id = int(fname.replace(".txt", ""))
        with open(os.path.join(docs_dir, fname), "r", errors="ignore") as f:
            docs[doc_id] = f.read()

print("Loaded documents:", len(docs))

train_map = {}

with open(training_file, "r") as f:
    for line in f:
        arr = list(map(int, line.split()))
        cls = arr[0]
        for d in arr[1:]:
            train_map[d] = cls

train_ids = list(train_map.keys())
X_text = [docs[i] for i in train_ids]
y = [train_map[i] for i in train_ids]

print("Training samples:", len(y))


# LOAD BERT-BASE MODEL

print("Loading BERT model...")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert = BertModel.from_pretrained("bert-base-uncased")
bert.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bert.to(device)
print("Using device:", device)


# FUNCTION TO GET BERT CLS EMBEDDING


def get_cls_embedding(text):
    tokens = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = bert(**tokens)

    cls_vec = outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()
    return cls_vec

# EXTRACT BERT EMBEDDINGS FOR TRAINING DOCS


print("Extracting BERT embeddings...")

X_embeddings = []
for i, text in enumerate(X_text):
    X_embeddings.append(get_cls_embedding(text))
    if (i+1) % 10 == 0:
        print(f"   Processed {i+1}/{len(X_text)}")

X_embeddings = np.array(X_embeddings)

print("Training embedding shape:", X_embeddings.shape)

# TRAIN/DEV SPLIT

X_train, X_dev, y_train, y_dev = train_test_split(
    X_embeddings, y, test_size=0.1, random_state=42, stratify=y
)

# TRAIN SVM LINEAR

svm_model = SVC(kernel="linear")
svm_model.fit(X_train, y_train)

print("SVM Linear model trained.")

# EVALUATION (OPTIONAL)

y_pred = svm_model.predict(X_dev)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_dev, y_pred, average="macro"
)

print("\n=== Evaluation ===")
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

# LOAD SAMPLE CSV (900 IDs TO PREDICT)

sample = pd.read_csv("hw2_sam.csv")  # must be in same folder
predict_ids = sample["Id"].tolist()

print("Loaded sample CSV with", len(predict_ids), "IDs")

# GET BERT EMBEDDINGS FOR EACH PREDICTION DOCUMENT

print("Extracting embeddings for prediction documents...")

X_pred_embed = []
for i, doc_id in enumerate(predict_ids):
    text = docs[doc_id]
    X_pred_embed.append(get_cls_embedding(text))
    if (i+1) % 20 == 0:
        print(f"   Processed {i+1}/{len(predict_ids)}")

X_pred_embed = np.array(X_pred_embed)

# APPLY SVM MODEL TO PREDICT 900 ROWS

pred_values = svm_model.predict(X_pred_embed)

# SAVE prediction.csv IN CORRECT FORMAT

output = pd.DataFrame({
    "Id": predict_ids,
    "Value": pred_values
})

output.to_csv("zengprediction.csv", index=False)
print("\n prediction.csv generated successfully!")
print(output.head())

