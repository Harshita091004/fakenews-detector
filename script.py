# %%
# IMPORTANT: RUN THIS CELL IN ORDER TO IMPORT YOUR KAGGLE DATA SOURCES,
# THEN FEEL FREE TO DELETE THIS CELL.
# NOTE: THIS NOTEBOOK ENVIRONMENT DIFFERS FROM KAGGLE'S PYTHON
# ENVIRONMENT SO THERE MAY BE MISSING LIBRARIES USED BY YOUR
# NOTEBOOK.
import kagglehub
emineyetm_fake_news_detection_datasets_path = kagglehub.dataset_download('emineyetm/fake-news-detection-datasets')
amirmotefaker_detecting_fake_news_dataset_path = kagglehub.dataset_download('amirmotefaker/detecting-fake-news-dataset')
saurabhshahane_fake_news_classification_path = kagglehub.dataset_download('saurabhshahane/fake-news-classification')
abdallahwagih_fake_real_data_path = kagglehub.dataset_download('abdallahwagih/fake-real-data')
clmentbisaillon_fake_and_real_news_dataset_path = kagglehub.dataset_download('clmentbisaillon/fake-and-real-news-dataset')
aadyasingh55_fake_news_classification_path = kagglehub.dataset_download('aadyasingh55/fake-news-classification')

print('Data source import complete.')


# %%
import kagglehub
abdallahwagih_fake_real_data_path = kagglehub.dataset_download('abdallahwagih/fake-real-data')

print('Data source import complete.')

# %%
# !python -m spacy download en_core_web_md

# %%
import os
import pandas as pd

# Data = pd.read_csv(os.path.join(abdallahwagih_fake_real_data_path, 'Fake_Real_Data.csv'))
Data = pd.read_csv("cleaned_data.csv")
Data.head()

# %%
Data.info()

# %%
Data.label.value_counts(normalize=True)

# %%
import matplotlib.pyplot as plt
import seaborn as sns

sns.countplot(data=Data, x='label', color='orange')
plt.show()

# %% [markdown]
# # Vectorization

# %% [markdown]
# ## Extracting Features through Tf-idf vectorizer

# %%
import spacy
tokenizer = spacy.load('en_core_web_md')
def preprocess(text):
    docs = tokenizer.pipe(
        text,
        disable=['parser', 'ner'],
        n_process=4,
        batch_size=64,
    )
    for doc in docs:
        yield " ".join([token.lemma_ for token in doc if not token.is_stop and not token.is_punct])

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
def vectorization(x_train, x_test):
    vect = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    x_train_vect = vect.fit_transform(x_train)
    x_test_vect = vect.transform(x_test)
    return x_train_vect, x_test_vect, vect

# %% [markdown]
# ## Encoding the Target

# %%
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
Data['label'] = le.fit_transform(Data['label'])

# %% [markdown]
# # Spliting data into x & y

# %%
# Data['Text'] = list(preprocess(Data['Text']))
# Data = pd.read_csv("cleaned_data.csv")
Data.to_csv("cleaned_data.csv", index=False)
x = Data['Text']
y = Data['label']

# %%
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
def vectorization(x_train, x_test):
    vect = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    x_train_vect = vect.fit_transform(x_train)
    x_test_vect = vect.transform(x_test)
    return x_train_vect, x_test_vect, vect

x_train, x_test, vect = vectorization(x_train, x_test)

# %% [markdown]
# # Model

# %%
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential

model = Sequential(
    [
        Dense(64, activation='relu', input_dim=x_train.shape[1]),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ]
)

# %%
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# %%
model.summary()

# %%
from tensorflow.keras.callbacks import EarlyStopping
earlystop = EarlyStopping(monitor='val_loss', patience=5)
model.fit(x_train, y_train, epochs=20, batch_size=32, validation_split=0.1, callbacks=earlystop)

# %% [markdown]
# # Evaluation

# %%
model.evaluate(x_test, y_test)

# %%
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
y_pred = model.predict(x_test)
y_pred_classes = (y_pred > 0.5).astype(int).flatten()
print(classification_report(y_test, y_pred_classes))

# %%
conf = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(6, 5))
sns.heatmap(conf,
            annot=True,
            fmt='d',
            cmap='plasma',
            xticklabels=le.classes_,
            yticklabels=le.classes_) # encoder's stored class names

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# %%
def predict_news(text, model, vectorizer, label_encoder, tokenizer_func):
    processed = list(preprocess([text]))[0]
    text_vect = vectorizer.transform([processed])

    prediction = model.predict(text_vect, verbose=0)
    pred_class = (prediction > 0.5).astype(int).flatten()[0]
    confidence = prediction[0][0] if pred_class == 1 else 1 - prediction[0][0]

    label = label_encoder.inverse_transform([pred_class])[0]
    if label == 0:
        label = "Fake"
    else:
        label = "Real"

    return label, confidence


# %%
def test_custom_article():
    print("\n" + "="*80)
    print("CUSTOM ARTICLE TESTING")
    print("="*80)

    article = input("Paste your news article here:\n\n")

    if article.strip():
        label, confidence = predict_news(article, model, vect, le, preprocess)
        print("\n" + "-"*80)
        print(f"Prediction: {label}")
        print(f"Confidence: {confidence:.2%}")
        print("="*80)
    else:
        print("No text entered.")


# %%
# test_custom_article()

# %%
# =============================
# SAVE ARTIFACTS FOR DEPLOYMENT
# =============================

import joblib
import json
import os

# Create folder for model artifacts
os.makedirs("saved_artifacts", exist_ok=True)

# 1. Save the trained Keras model (native .keras format)
model.save("saved_artifacts/fake_news_model.keras")

# 2. Save the fitted TF-IDF vectorizer
joblib.dump(vect, "saved_artifacts/tfidf_vectorizer.joblib")

# 3. Save the fitted LabelEncoder
joblib.dump(le, "saved_artifacts/label_encoder.joblib")

# 4. Save metadata (useful for your API)
metadata = {
    "model_name": "fake_news_model",
    "model_version": "v1",
    "keras_model_file": "fake_news_model.keras",
    "vectorizer_file": "tfidf_vectorizer.joblib",
    "label_encoder_file": "label_encoder.joblib",
    "max_features": 10000,
    "ngram_range": [1, 2],
    "spaCy_model": "en_core_web_md",
}

with open("saved_artifacts/metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("All model artifacts saved successfully!")



