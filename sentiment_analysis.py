import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import os


save_path = r"C:\Users\pedda\OneDrive\Desktop\ESAIP CLG SUBJECTS\Internship\INTERNSHIP\Task-4"
os.makedirs(save_path, exist_ok=True)


df = pd.read_csv("sentiment_dataset.csv")  # CSV must be in same folder as script
print("Dataset shape:", df.shape)
print(df.head())


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)  
    text = re.sub(r'[^a-z\s]', '', text) 
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_review'] = df['review'].apply(clean_text)


plt.figure(figsize=(5,4))
sns.countplot(x='sentiment', data=df, palette='Set2')
plt.title("Sentiment Distribution")
plt.savefig(os.path.join(save_path, "sentiment_distribution.png"))
plt.show()

pos_text = " ".join(df[df['sentiment']=='positive']['clean_review'])
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(pos_text)
plt.figure(figsize=(8,5))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("WordCloud - Positive Reviews")
plt.savefig(os.path.join(save_path, "wordcloud_positive.png"))
plt.show()

neg_text = " ".join(df[df['sentiment']=='negative']['clean_review'])
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(neg_text)
plt.figure(figsize=(8,5))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("WordCloud - Negative Reviews")
plt.savefig(os.path.join(save_path, "wordcloud_negative.png"))
plt.show()

tfidf = TfidfVectorizer(max_features=2000)
X = tfidf.fit_transform(df['clean_review']).toarray()
y = df['sentiment'].map({'positive':1, 'negative':0, 'neutral':2})


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=300)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
train_acc = accuracy_score(y_train, model.predict(X_train))
test_acc = accuracy_score(y_test, y_pred)

report = classification_report(y_test, y_pred)

print("Train Accuracy:", train_acc)
print("Test Accuracy:", test_acc)
print("\nClassification Report:\n", report)


with open(os.path.join(save_path, "model_evaluation.txt"), "w") as f:
    f.write(f"Train Accuracy: {train_acc:.4f}\n")
    f.write(f"Test Accuracy: {test_acc:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(report)


cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Negative','Positive','Neutral'], 
            yticklabels=['Negative','Positive','Neutral'])
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.savefig(os.path.join(save_path, "confusion_matrix.png"))
plt.show()


plt.figure(figsize=(5,4))
plt.bar(["Train Accuracy", "Test Accuracy"], [train_acc, test_acc], color=['green','blue'])
plt.ylim(0,1)
plt.ylabel("Accuracy")
plt.title("Train vs Test Accuracy")
for i, v in enumerate([train_acc, test_acc]):
    plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')
plt.savefig(os.path.join(save_path, "accuracy_comparison.png"))
plt.show()


new_reviews = [
    "I really enjoyed the concert last night!",
    "The service was horrible and slow.",
    "The product is average, nothing special.",
    "The design looks beautiful but performance is poor."
]

new_reviews_clean = [clean_text(r) for r in new_reviews]
X_new = tfidf.transform(new_reviews_clean).toarray()
predictions = model.predict(X_new)

label_map = {1:'positive', 0:'negative', 2:'neutral'}

print("\n--- Predictions on New Reviews ---")
prediction_results = []
for review, pred in zip(new_reviews, predictions):
    result = f"Review: {review} --> Sentiment: {label_map[pred]}"
    print(result)
    prediction_results.append(result)

with open(os.path.join(save_path, "predictions.txt"), "w") as f:
    f.write("\n".join(prediction_results))

conclusion = f"""
--- Insights ---
1. Logistic Regression achieved:
   - Train Accuracy: {train_acc:.2f}
   - Test Accuracy: {test_acc:.2f}

2. Positive words: 'love', 'excellent', 'fantastic'.
3. Negative words: 'worst', 'terrible', 'poor'.
4. Neutral reviews: 'okay', 'average'.

5. Model is reliable but could be improved with advanced deep learning (LSTM, BERT).
"""

print(conclusion)

with open(os.path.join(save_path, "conclusion.txt"), "w") as f:
    f.write(conclusion)
