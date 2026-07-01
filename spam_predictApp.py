import streamlit as st
import pandas as pd
import numpy as np
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
lemmatizer=WordNetLemmatizer()
import string
import time



stop_words=set(stopwords.words('english'))

def cleaned_text(text):
    text=text.lower()
    text=nltk.word_tokenize(text)

    y=[]
    for i in text:
        if i.isalnum():
            y.append(i)

    text=y[:]
    y.clear()

    for i in text:
        if i not in stop_words and i not in string.punctuation:
            y.append(i)

    text=y[:]
    y.clear()
    for i in text:
        y.append(lemmatizer.lemmatize(i))

    return " ".join(y)

tfidf=pickle.load(open('vectorizer.pkl','rb'))
model=pickle.load(open('model.pkl','rb'))



st.title("SPAM MESSAGES PREDICTION")
st.markdown('Spam-ham Prediction using Scikit-Learn')

with st.sidebar:
    st.header('About this app')
    st.info('This model predicts Spam Messages using' 
            'TFIDF + Multinomial Naive Bayes!!')
    
    st.success("MOdel Used -> MultiNomial Naive Bayes!")


st.header('You Need to First Enter the Message')
input_text=st.text_area("Enter The Message")

st.caption("Once you click the button The model will show the Result")
if st.button('Predict'):
    with st.spinner('Model is Analyzing'):
        time.sleep(2)


        transform_text=cleaned_text(input_text)
        vector_input=tfidf.transform([transform_text])
        result=model.predict(vector_input)[0]
        if result ==1:
            st.header("Spam")
        else:
            st.header("Not Spam")

    st.toast('Prediction Completed!')




























