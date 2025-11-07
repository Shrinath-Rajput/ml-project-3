# ml-project-3
Gmail Recognzation

 Project Workflow
 Step 1: Data Collection
Emails or sample Gmail data are gathered from a CSV/text dataset containing labeled messages (e.g., spam, promotions, social, etc.).
 Step 2: Data Preprocessing
Raw emails are cleaned using:

Lowercasing

Removing punctuation, numbers, and URLs

Tokenization

Stopword removal

Lemmatization


 Step 3: Feature Extraction
Each cleaned email is converted into a numeric vector using TF-IDF (Term Frequency – Inverse Document Frequency), allowing the machine learning model to understand the importance of each word.
 Step 4: Model Training
Models like:
Logistic Regression
Random Forest
Naive Bayes
are trained and compared based on accuracy and precision metrics.

 Step 5: Evaluation
Performance is measured using:

Accuracy Score

Confusion Matrix

Precision, Recall, F1-Score

 Step 6: Streamlit Web App
The trained model is deployed through Streamlit, enabling users to:

Paste Gmail text

Click “Predict”

Instantly view the category with probability and visualization

 Application Overview

Simple web interface built using Streamlit

Real-time classification results

Option to reset or re-test messages

Visualization of word frequency or confidence bar chart

 Highlights

Clean architecture and modular design

Lightweight web app for instant predictions

Works fully offline after setup

Great combination of Machine Learning + NLP + Streamlit Deployment

 Future Enhancements
 Integration with Gmail API to fetch live mails
 Deep Learning model (like BERT or LSTM) for improved accuracy
 Convert to mobile web view or Android app using Streamlit cloud
 Deploy online using Streamlit Cloud or Hugging Face Spaces
 Personalized spam filters and sender reputation tracking

Developed By
Shrinath Rajput
AI & ML Enthusiast | Python Developer
LinkedIn:https://www.linkedin.com/in/shrinath-rajput-91b437253/
GitHub: https://github.com/Shrinath-Rajput/ml-project-3

