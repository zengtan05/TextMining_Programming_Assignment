import os
import zipfile
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import label_binarize
from sklearn.metrics import precision_recall_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB

# ZIP EXTRACTION
zip_path = "TM.zip"
password = b"TM2025"

with zipfile.ZipFile(zip_path, "r") as zf:
    top_level = zf.namelist()[0].split('/')[0]
    zf.extractall(pwd=password)

print("Extracted folder:", top_level)

docs_dir = top_level
training_file = "training.txt"

# LOAD DOCUMENTS
docs = {}
for fname in os.listdir(docs_dir):
    if fname.endswith(".txt"):
        did = int(fname.replace(".txt", ""))
        with open(os.path.join(docs_dir, fname),'r',errors='ignore') as ftxt:
            docs[did] = ftxt.read()

# LOAD LABELS
train_map = {}
with open(training_file,'r') as f:
    for line in f:
        arr = list(map(int,line.split()))
        cls = arr[0]
        for doc_id in arr[1:]:
            train_map[doc_id] = cls

train_ids = list(train_map.keys())
X = [docs[i] for i in train_ids]
y = [train_map[i] for i in train_ids]

# SPLIT DATA
X_train, X_dev, y_train, y_dev = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)

# MULTI-HOT VECTORIZATION
bin_vec = CountVectorizer(binary=True, stop_words='english')
X_train_bin = bin_vec.fit_transform(X_train)
X_dev_bin = bin_vec.transform(X_dev)

# TRAIN NB
nb = BernoulliNB()
nb.fit(X_train_bin, y_train)

# PR CURVE DATA
classes = list(range(1,14))
y_dev_bin = label_binarize(y_dev, classes=classes)
nb_scores = nb.predict_proba(X_dev_bin)

precision = {}
recall = {}

for i in range(13):
    precision[i], recall[i], _ = precision_recall_curve(y_dev_bin[:,i], nb_scores[:,i])

precision["micro"], recall["micro"], _ = precision_recall_curve(y_dev_bin.ravel(), nb_scores.ravel())
auc_micro = auc(recall["micro"], precision["micro"])

# PLOT
plt.figure(figsize=(7,5))
plt.plot(recall["micro"], precision["micro"], label=f"Micro-average (AUC={auc_micro:.2f})")
plt.title("Precision-Recall Curve (Bernoulli Naive Bayes)")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid(True)
plt.show()
