from nltk.tokenize import word_tokenize
import contractions
import re
from nltk.corpus import stopwords
import spacy


def clean_and_tokenize(text):
    text = text.lower()
    text = contractions.fix(text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return word_tokenize(text)


stop_words = set(stopwords.words('english'))
stop_words.difference_update({'not', 'no', 'nor'})

def remove_stopwords(tokens):
    return [
        word 
        for word in tokens 
        if word not in stop_words
    ]


custom_words = {"please", "help"}

def remove_custom_words(tokens):
    return [token for token in tokens if token not in custom_words]


nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

def lemmatize(tokens):

    text = " ".join(tokens)
    doc = nlp(text)
    
    return [
        token.lemma_
        for token in doc
    ]


def preprocess_for_model(tokens):
    tokens = clean_and_tokenize(tokens)
    tokens = remove_stopwords(tokens)
    tokens = remove_custom_words(tokens)
    tokens = lemmatize(tokens)

    return " ".join(tokens)


def preprocess_documents(texts):
    return [preprocess_for_model(text) for text in texts]