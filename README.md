# 📩 Spam-Ham Message Classifier

A Natural Language Processing (NLP) project that classifies messages as Spam or Ham using Machine Learning techniques. The project utilizes text preprocessing, TF-IDF vectorization, and classification algorithms to accurately identify unwanted messages.

## 📌 Project Overview

Spam messages are a common problem in digital communication. This project aims to automatically classify incoming messages as Spam or Ham using NLP and Machine Learning.

## 🎯 Objectives

- Clean and preprocess text data.
- Extract meaningful features from messages.
- Build a Machine Learning classification model.
- Detect spam messages with high accuracy.
- Demonstrate practical NLP implementation.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-Learn
- Flask
- Jupyter Notebook

## 📝 Text Preprocessing

The following preprocessing steps were applied:

- Convert text to lowercase
- Tokenization
- Remove punctuation
- Remove stopwords
- Stemming
- Text cleaning

## 🔍 Feature Engineering

Messages were transformed into numerical features using:

- TF-IDF Vectorization

## 🤖 Machine Learning Models

The following classification models were explored:

- Naive Bayes
- Logistic Regression

## 📈 Evaluation Metrics

Model performance was measured using:

- Accuracy Score
- Precision
- Recall
- F1 Score
- Confusion Matrix

## 📊 Key Insights

- Text preprocessing significantly improved classification accuracy.
- TF-IDF effectively captured important words and phrases.
- Naive Bayes performed well for spam detection tasks.
- Proper feature extraction improved model generalization.

## 🌐 Web Application

A Flask-based web application was developed to allow users to:

- Enter a message
- Predict whether the message is Spam or Ham
- View instant classification results

## 📂 Project Structure

├── Spam_Ham_Classifier.ipynb
├── spam.csv
├── vectorizer.pkl
├── model.pkl
├── app.py
├── templates/
├── static/
└── README.md

## 🚀 Future Improvements

- Deploy the application to cloud platforms.
- Support multiple languages.
- Train on larger datasets.
- Improve prediction accuracy with advanced NLP techniques.

## 👨‍💻 Author

**Ankit Maurya**  
B.Tech Graduate in Computer Science & Engineering  
Aspiring Data Analyst | Machine Learning Enthusiast

⭐ If you found this project useful, consider giving it a star.
