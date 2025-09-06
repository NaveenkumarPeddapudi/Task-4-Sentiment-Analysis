COMPANY: CODTECH IT SOLUTIONS

NAME: PEDDAPUDI NAVEENKUMAR

INTERN ID: CT08DH1065

DOMAIN: Data Analysis

DURATION: 4 WEEEKS

MENTOR: NEELA SANTOSH
 **Task 4: Sentiment Analysis (CodTech Internship)** project:

---

# Sentiment Analysis - CodTech Internship Task 4

**Author:** Naveenkumar
**Date:** 2025


---

## Project Overview

This project performs **sentiment analysis** on a dataset of 5000 textual reviews. The goal is to classify reviews as **positive, negative, or neutral** using a **Logistic Regression** model.

The project includes:

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* TF-IDF vectorization
* Model training, evaluation, and visualization
* Predictions on new reviews

---

## Features

1. **Data Cleaning**

   * Converts text to lowercase
   * Removes URLs and special characters
   * Removes extra whitespace

2. **Exploratory Data Analysis (EDA)**

   * Sentiment distribution plot
   * WordClouds for positive and negative reviews

3. **Machine Learning**

   * TF-IDF vectorization with a maximum of 2000 features
   * Logistic Regression for sentiment classification
   * Train/test split with 80/20 ratio
   * Evaluation using accuracy, confusion matrix, and classification report

4. **Visualizations**

   * Sentiment distribution bar chart
   * WordClouds for positive and negative reviews
   * Confusion matrix heatmap
   * Train vs Test accuracy bar chart

5. **Predictions on New Reviews**

   * Supports prediction on custom text reviews
   * Saves results to `predictions.txt`

6. **Conclusion**

   * Summarizes insights and model performance
   * Highlights common positive, negative, and neutral words
   * Suggests possible improvements with deep learning models (LSTM, BERT)

---

## Dependencies

The following Python packages are required:

```bash
pandas
numpy
matplotlib
seaborn
scikit-learn
wordcloud
```

Install them using:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn wordcloud
```

---

## File Structure

```
Task-4/
│
├─ sentiment_dataset_5000.csv      # Dataset file
├─ task4_sentiment_analysis.py     # Main Python script
├─ sentiment_distribution.png      # Sentiment distribution chart
├─ wordcloud_positive.png          # WordCloud of positive reviews
├─ wordcloud_negative.png          # WordCloud of negative reviews
├─ confusion_matrix.png            # Confusion matrix heatmap
├─ accuracy_comparison.png         # Train vs Test accuracy chart
├─ model_evaluation.txt            # Model evaluation results
├─ predictions.txt                 # Predictions on new reviews
├─ conclusion.txt                  # Summary and insights
└─ README.md                       # This file
```

---

## How to Run

1. Place `sentiment_dataset_5000.csv` in the same folder as the script.
2. Update the `save_path` in the script if needed.
3. Run the script:

```bash
python task4_sentiment_analysis.py
```

4. All outputs (plots, evaluation, predictions, conclusion) will be saved automatically in the `Task-4` folder.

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

* Logistic Regression achieved **high accuracy** for positive and negative sentiments.
* Positive words: `love`, `excellent`, `fantastic`
* Negative words: `worst`, `terrible`, `poor`
* Neutral reviews contain words like `okay` and `average`
* Model performance can be further improved using **deep learning approaches** (LSTM, BERT).

---

**Project completed as part of CodTech Internship Task 4**

