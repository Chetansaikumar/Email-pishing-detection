import pandas as pd
import numpy as np
import re
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import joblib
from nltk.corpus import stopwords
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
import nltk
import logging

nltk.download('stopwords')
STOPWORDS = set(stopwords.words("english"))

# Configure logging
logging.basicConfig(filename='phishing_detection.log', level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

def clean_email_body(email_body):
    email_body = re.sub(r'[^a-zA-Z\s]', '', email_body)  # Remove non-alphabetic characters
    email_body = ' '.join([word.lower() for word in email_body.split() if word.lower() not in STOPWORDS])
    return email_body


def extract_url_features(email_body):
    urls = re.findall(r'(https?://[^\s]+)', email_body)
    features = []
    
    for url in urls:
        parsed_url = urlparse(url)
        domain_length = len(parsed_url.netloc)
        path_length = len(parsed_url.path)
        protocol = 1 if parsed_url.scheme in ['http', 'https'] else 0

        features.extend([domain_length, path_length, protocol])
        
        try:
            response = requests.get(url, timeout=3)
            status_code = response.status_code
            features.append(status_code)
        except requests.exceptions.RequestException:
            features.append(0)  # If request fails, assume unsafe URL
    
    return np.mean(features) if features else 0


def train_model(data):
    data['cleaned_body'] = data['email_body'].apply(clean_email_body)
    data['url_features'] = data['email_body'].apply(extract_url_features)
    
    X_text = data['cleaned_body']
    X_url = data[['url_features']]
    y = data['label']
    
    # TF-IDF Vectorizer for text processing
    text_vectorizer = TfidfVectorizer()
    
    # Convert text to features
    X_text_transformed = text_vectorizer.fit_transform(X_text)
    
    # Train Naïve Bayes Model
    model = make_pipeline(text_vectorizer, MultinomialNB())
    model.fit(X_text, y)
    
    joblib.dump(model, 'phishing_model.pkl')
    logging.info("Model trained and saved successfully.")


def predict_phishing(model, email_body):
    cleaned_body = clean_email_body(email_body)
    url_features = extract_url_features(email_body)
    
    # Transform the input
    prediction = model.predict([cleaned_body])
    probability = model.predict_proba([cleaned_body])[0][1]  # Probability of phishing
    
    return ('Phishing' if prediction[0] == 1 else 'Safe', probability)


def main():
    st.image("logo.JPEG", width=700) 
    st.title("AI-Powered Phishing Detection System")
    
    try:
        model = joblib.load('phishing_model.pkl')
        st.success("Model loaded successfully!")
    except:
        st.warning("No trained model found. Please train the model first.")
    
    email_input = st.text_area("Enter the Email Body to Check:", height=200)
    
    if st.button("Check Phishing"):
        if email_input:
            result, confidence = predict_phishing(model, email_input)
            
            if result == "Phishing":
                st.error(f"Phishing Detected! Confidence: {confidence:.2f}")
            else:
                st.success(f"Safe Email! Confidence: {confidence:.2f}")
        else:
            st.warning("Please enter an email body for analysis.")
    
    st.subheader("Train the Model (Optional)")
    uploaded_file = st.file_uploader("Choose a CSV file with email data", type="csv")
    
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        if 'email_body' in data.columns and 'label' in data.columns:
            st.info("Training the model with the uploaded data...")
            train_model(data)
            st.success("Model trained and saved successfully!")
            logging.info("Model trained from uploaded data.")

if __name__ == '__main__':
    main()
