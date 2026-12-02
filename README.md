# Movie Review Sentiment Analysis

## Overview

A binary sentiment classification project that predicts whether a movie review expresses a positive or negative sentiment using traditional machine learning and Natural Language Processing (NLP) techniques.

The project explores different text representation techniques, classification algorithms and hyperparameter configurations to improve classification performance.

## Dataset

The project uses the [IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) available on Kaggle.

| Attribute | Details |
|---|---|
| Total reviews | 50,000 |
| Positive reviews | 25,000 |
| Negative reviews | 25,000 |
| Training samples | 40,000 |
| Testing samples | 10,000 |
| Missing values | 0 |

An 80:20 stratified train-test split was performed using a random state of 42.

## Model Development

Several approaches were explored throughout the experimentation process:

- CountVectorizer with Logistic Regression
- TF-IDF with Logistic Regression
- Hyperparameter tuning
- Linear Support Vector Classification (LinearSVC)
- Character-level n-grams
- Combined word-level and character-level features

The final model uses TF-IDF with word-level unigrams and bigrams, combined with LinearSVC.

## Model Configurations

| Parameter | Version 1 | Version 2 (Final) |
|---|---|---|
| Vectorisation | TF-IDF | TF-IDF |
| N-gram range | (1, 2) | (1, 2) |
| Classifier | Logistic Regression | LinearSVC |
| Regularisation parameter (C) | 75 | 10 |

## Final Model Performance

The final model achieved a recorded test accuracy of **92.17%**.

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 4,572 | 428 |
| Positive | 355 | 4,645 |

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Natural Language Processing
- TF-IDF
- Logistic Regression
- Linear Support Vector Classification

## Repository Structure

- `sa_v1.py` — TF-IDF with Logistic Regression.
- `sa_v2.py` — Final sentiment classification model using LinearSVC.
- `requirements.txt` — Project dependencies.
- `README.md` — Project documentation.

## Installation and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle using the link provided above. Extract the CSV file, rename it to `reviews_dataset.csv` and place it in the repository's root directory.

Run either model:

```bash
python sa_v1.py
python sa_v2.py
```

Both scripts output the accuracy, confusion matrix and classification report.

## Limitations

The model may struggle with:

- Sarcasm and irony.
- Reviews containing mixed opinions.
- Context-dependent expressions.
- Reviews where the overall sentiment becomes clear only towards the end.

## Reproducibility

The dataset used during development has been verified against the linked Kaggle dataset, including review texts, sentiment labels and row ordering.

Exact reproduction of the recorded results may depend on compatible library versions.

## Licence

The source code is released under the MIT Licence. The dataset is not distributed with this repository and remains subject to its original terms of use.
