import json
import numpy as np
import random
import pickle
import os

import nltk
from nltk.stem.lancaster import LancasterStemmer

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

stemmer = LancasterStemmer()
nltk.download("punkt")

# ================= PATH SETUP =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
SAMPLE_JSON_PATH = os.path.join(BASE_DIR, "sample.json")
PICKLE_PATH = os.path.join(ASSETS_DIR, "input_data.pickle")
MODEL_PATH = os.path.join(ASSETS_DIR, "chatbot.keras")

# ================= LOAD INTENTS =================
with open(SAMPLE_JSON_PATH, encoding="utf-8") as f:
    data = json.load(f)

# ================= LOAD / BUILD TRAINING DATA =================
if os.path.exists(PICKLE_PATH):
    with open(PICKLE_PATH, "rb") as f:
        words, labels, training, output = pickle.load(f)
else:
    words = []
    labels = []
    docs_x = []
    docs_y = []

    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            wrds = nltk.word_tokenize(pattern)
            words.extend(wrds)
            docs_x.append(wrds)
            docs_y.append(intent["tag"])

        if intent["tag"] not in labels:
            labels.append(intent["tag"])

    words = [stemmer.stem(w.lower()) for w in words if w != "?"]
    words = sorted(set(words))
    labels = sorted(labels)

    training = []
    output = []

    out_empty = [0] * len(labels)

    for x, doc in enumerate(docs_x):
        bag = []
        wrds = [stemmer.stem(w.lower()) for w in doc]

        for w in words:
            bag.append(1 if w in wrds else 0)

        output_row = out_empty[:]
        output_row[labels.index(docs_y[x])] = 1

        training.append(bag)
        output.append(output_row)

    training = np.array(training)
    output = np.array(output)

    os.makedirs(ASSETS_DIR, exist_ok=True)
    with open(PICKLE_PATH, "wb") as f:
        pickle.dump((words, labels, training, output), f)

# ================= MODEL =================
model = Sequential([
    Dense(8, activation="relu", input_shape=(training.shape[1],)),
    Dense(8, activation="relu"),
    Dense(output.shape[1], activation="softmax")
])

model.compile(
    optimizer=Adam(learning_rate=0.01),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(training, output, epochs=1000, batch_size=8, verbose=1)

model.save(MODEL_PATH)

print("✅ Chatbot model trained and saved successfully")