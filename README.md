# Swynex
# Robust Narrative Categorization for Customer Complaints

**SWYNEX Internship – Final Project Submission**

## 1. Project Overview

This project develops an end-to-end Machine Learning pipeline to classify highly imbalanced financial consumer complaint narratives into 11 distinct product categories.

Using Natural Language Processing (NLP), TF-IDF vectorization, and Logistic Regression, the project addresses the challenge of accurately identifying complaints belonging to underrepresented categories.

A cost-sensitive learning approach using `class_weight='balanced'` was implemented to improve the model's ability to recognize minority-class complaints.

## 2. Dataset Description

- **Dataset Source:** CFPB Consumer Complaint Database
- **Data Type:** Financial consumer complaint narratives
- **Number of Categories:** 11
- **Majority Class:** Credit reporting or other personal consumer reports
- **Dataset Imbalance:** 92.74% belongs to the majority category.

## 3. Methodology

1. Data loading and preprocessing.
2. Text cleaning and normalization.
3. TF-IDF vectorization using 5,000 features.
4. Stratified training and testing split.
5. Baseline Logistic Regression model training.
6. Improved Logistic Regression using `class_weight='balanced'`.
7. Performance evaluation using accuracy, macro F1-score, weighted F1-score and confusion matrix.

## 4. Model Performance

| Metric | Original Model | Improved Model |
|---|---:|---:|
| Accuracy | 98.73% | 98.47% |
| Macro F1-score | 69.34% | 73.53% |

The improved model achieved a higher macro F1-score, indicating better overall performance across minority and majority categories, despite a slight reduction in accuracy.

## 5. Repository Contents

- `CCDB_Export_21_August_2026.zip` – Original dataset archive (if included).
- `model_evaluation_metrics.json` – Exported model evaluation metrics.
- `SWYNEX_Internship_Report.pdf` – Detailed project report.
- `Customer_Complaints_Classifier.ipynb` – Google Colab implementation notebook.
- `confusion_matrix.png` – Model evaluation visualization (if included).

## 6. Setup and Execution

1. Open the notebook in Google Colab.
2. Upload the required dataset archive.
3. Run the notebook cells to extract and preprocess complaint narratives.
4. Execute the training cells to build the baseline and improved models.
5. Review the evaluation metrics, confusion matrix and performance comparison.

## 7. Conclusion

The project demonstrates how NLP and cost-sensitive Machine Learning can improve multi-class complaint classification under severe class imbalance. The improved model achieved a macro F1-score of 73.53%, demonstrating better balance across complaint categories.

**Internship:** SWYNEX  
**Project Domain:** Machine Learning and Natural Language Processing
