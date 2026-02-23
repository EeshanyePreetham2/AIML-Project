# ==============================
# Resume Classification Project
# ==============================

import warnings
warnings.filterwarnings('ignore')

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.gridspec import GridSpec
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics


def process():

    # ==============================
    # 1. FILE PATH (CHANGE ONLY IF NEEDED)
    # ==============================

    base_path = r"C:\Users\Eeshanye Preetham\OneDrive\Desktop\Internship\Resume Extraction"
    train_file = os.path.join(base_path, "UpdatedResumeDataSet.csv")
    test_file = os.path.join(base_path, "testes.csv")

    # ==============================
    # 2. CREATE OUTPUT FOLDER
    # ==============================

    output_folder = os.path.join(base_path, "output")
    os.makedirs(output_folder, exist_ok=True)

    # ==============================
    # 3. LOAD TRAINING DATA
    # ==============================

    resumeDataSet = pd.read_csv(train_file, encoding='utf-8')

    # ==============================
    # 4. EDA VISUALIZATION
    # ==============================

    plt.figure(figsize=(12, 10))
    sns.countplot(y="Category", data=resumeDataSet)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "jobcategory_details.png"))
    plt.close()

    # Pie Chart
    targetCounts = resumeDataSet['Category'].value_counts()
    targetLabels = targetCounts.index

    plt.figure(figsize=(10, 10))
    plt.pie(targetCounts, labels=targetLabels, autopct='%1.1f%%', shadow=True)
    plt.title("CATEGORY DISTRIBUTION")
    plt.savefig(os.path.join(output_folder, "category_dist.png"))
    plt.close()

    # ==============================
    # 5. CLEANING FUNCTION
    # ==============================

    def cleanResume(text):
        text = re.sub(r'http\S+', ' ', text)
        text = re.sub(r'\bRT\b|\bcc\b', ' ', text)
        text = re.sub(r'#\S+', '', text)
        text = re.sub(r'@\S+', ' ', text)
        text = re.sub(r'[^\x00-\x7f]', ' ', text)
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    resumeDataSet['cleaned_resume'] = resumeDataSet['Resume'].apply(cleanResume)

    # ==============================
    # 6. LABEL ENCODING
    # ==============================

    le = LabelEncoder()
    resumeDataSet['Category'] = le.fit_transform(resumeDataSet['Category'])

    requiredText = resumeDataSet['cleaned_resume'].values
    requiredTarget = resumeDataSet['Category'].values

    # ==============================
    # 7. TF-IDF VECTORIZATION
    # ==============================

    word_vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        stop_words='english',
        max_features=1500
    )

    WordFeatures = word_vectorizer.fit_transform(requiredText)

    # ==============================
    # 8. TRAIN TEST SPLIT
    # ==============================

    X_train, X_test, y_train, y_test = train_test_split(
        WordFeatures, requiredTarget, test_size=0.2, random_state=42
    )

    # ==============================
    # 9. MODEL TRAINING
    # ==============================

    clf = OneVsRestClassifier(KNeighborsClassifier())
    clf.fit(X_train, y_train)

    # ==============================
    # 10. MODEL EVALUATION
    # ==============================

    print("\nTraining Accuracy: {:.2f}".format(clf.score(X_train, y_train)))
    print("Testing Accuracy: {:.2f}".format(clf.score(X_test, y_test)))

    prediction = clf.predict(X_test)
    print("\nClassification Report:\n")
    print(metrics.classification_report(y_test, prediction))

    print("Classes:", le.classes_)

    # ==============================
    # 11. LOAD TEST DATA
    # ==============================

    testData = pd.read_csv(test_file, encoding='utf-8')
    testData['cleaned_resume'] = testData['Resume'].apply(cleanResume)

    requiredText = testData['cleaned_resume'].values
    WordFeatures_test = word_vectorizer.transform(requiredText)

    # ==============================
    # 12. PREDICTION
    # ==============================

    prediction = clf.predict(WordFeatures_test)

    print("\nPredicted Class Index:", prediction)

    # Convert predicted index to actual category name
    predicted_category = le.inverse_transform(prediction)

    print("\nPredicted Category:", predicted_category)

    return predicted_category


# Run the function
if __name__ == "__main__":
    process()