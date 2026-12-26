# Fake Job Post Detection Using Machine Learning

## Project Overview
Fake Job Post Detection is a machine learning project developed to identify fraudulent job advertisements using text-based features from job postings.

The project uses Natural Language Processing (NLP) techniques and a Random Forest Classifier to classify job postings as genuine or fraudulent.

## Objectives
- Identify potentially fraudulent job advertisements.
- Analyse job-posting information using machine learning.
- Help job seekers become more aware of fake job postings.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Random Forest Classifier

## Dataset
The project uses a fake job postings dataset containing information such as:
- Job title
- Location
- Company profile
- Job description
- Requirements
- Employment type
- Required education

## Project Workflow

1. Load the job-posting dataset using Pandas.
2. Remove unnecessary columns and handle missing values.
3. Combine relevant job-posting text fields.
4. Clean the text by converting it to lowercase and removing punctuation.
5. Apply TF-IDF Vectorization to convert text into numerical features.
6. Split the dataset into training and testing sets.
7. Train a Random Forest Classification model.
8. Evaluate the model using accuracy, confusion matrix and classification report.
9. Save the trained model and TF-IDF vectorizer using Pickle.

## Machine Learning Algorithm
**Random Forest Classifier**

The model uses multiple decision trees to make predictions and classify job postings.

## My Contribution
This was a team project. My responsibilities included:
- Data preprocessing.
- Feature extraction.
- Working on model accuracy.

## Project Purpose
The main purpose of this project is to use machine learning techniques to identify potentially fraudulent job advertisements and support safer job searching.

## Note
The trained model and TF-IDF vectorizer are generated when the training script is executed. The dataset is required to run the training process.
