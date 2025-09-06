COMPANY: CODTECH IT SOLUTIONS

NAME: PEDDAPUDI NAVEENKUMAR

INTERN ID: CT08DH1065

DOMAIN: Data Analysis

DURATION: 4 WEEEKS

MENTOR: NEELA SANTOSH
 # Sentiment Analysis - CodTech Internship Task 4

**Author:** Naveenkumar
**Date:** 2025
**Project Location:** `Task-4/`

---

## Project Overview

This project performs **sentiment analysis** on a dataset of 5000 textual reviews. It classifies reviews as **positive, negative, or neutral** using **Logistic Regression**.

It includes:

* Data cleaning
* Exploratory Data Analysis (EDA)
* TF-IDF vectorization
* Model training, evaluation, and visualization
* Predictions on new reviews

---

## Features

1. **Data Cleaning**

   * Lowercase conversion
   * URL and special character removal
   * Extra whitespace removal

2. **Exploratory Data Analysis (EDA)**

   * Sentiment distribution chart

   ![Sentiment Distribution](sentiment_distribution.png)

   * WordClouds:

   **Positive Reviews**
   ![Positive WordCloud](wordcloud_positive.png)

   **Negative Reviews**
   ![Negative WordCloud](wordcloud_negative.png)

3. **Machine Learning**

   * TF-IDF vectorization (max 2000 features)
   * Logistic Regression for classification
   * Train/test split (80/20)
   * Evaluation using accuracy, confusion matrix, classification report

4. **Visualizations**

   * Confusion Matrix:

   ![Confusion Matrix](confusion_matrix.png)

   * Train vs Test Accuracy:

   ![Accuracy Comparison](accuracy_comparison.png)

5. **Predictions on New Reviews**

   * Save results to `predictions.txt`

---

## Dependencies

```bash
pandas
numpy
matplotlib
seaborn
scikit-learn
wordcloud
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn wordcloud
```

---

## File Structure

```
Task-4/
│
├─ sentiment_dataset_5000.csv
├─ task4_sentiment_analysis.py
├─ sentiment_distribution.png
├─ wordcloud_positive.png
├─ wordcloud_negative.png
├─ confusion_matrix.png
├─ accuracy_comparison.png
├─ model_evaluation.txt
├─ predictions.txt
├─ conclusion.txt
└─ README.md
```

---

## How to Run

1. Place `sentiment_dataset_5000.csv` in the same folder as the script.
2. Update `save_path` if needed.
3. Run the script:

```bash
python task4_sentiment_analysis.py
```

All outputs will be saved automatically in the folder.

---

## Sample Predictions

| Review                                              | Sentiment |
| --------------------------------------------------- | --------- |
| I really enjoyed the concert last night!            | Positive  |
| The service was horrible and slow.                  | Negative  |
| The product is average, nothing special.            | Neutral   |
| The design looks beautiful but performance is poor. | Negative  |

---

## Insights

* Logistic Regression achieved high accuracy for positive and negative sentiments.
* Common Positive words: `love`, `excellent`, `fantastic`
* Common Negative words: `worst`, `terrible`, `poor`
* Neutral reviews often contain `okay`, `average`
* Model performance can improve using **LSTM or BERT**

---

**Project completed as part of CodTech Internship Task 4**
