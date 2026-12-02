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
|
