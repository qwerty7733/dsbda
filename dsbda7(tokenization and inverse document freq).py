import nltk
import re
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# 1. Download required NLTK packages
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('omw-1.4')

text = "Tokenization is the first step in text analytics. The process of breaking down a text paragraph into smaller chunks such as words or sentences is called Tokenization."

# 2. Tokenization
print("--- Tokenization ---")
print("Sentence Tokenization:", sent_tokenize(text))
tokens = word_tokenize(text)
print("Word Tokenization:", tokens)

# 3. Removing Punctuations and Stop Words
print("\n--- Stop Words Removal ---")
stop_words = set(stopwords.words("english"))
# Using regular expressions to remove punctuation
clean_text = re.sub('[^a-zA-Z]', ' ', text).lower()
clean_tokens = word_tokenize(clean_text)

filtered_text = [w for w in clean_tokens if w not in stop_words]
print("Tokenized Sentence:", clean_tokens)
print("Filtered Sentence:", filtered_text)

# 4. Stemming
print("\n--- Stemming ---")
ps = PorterStemmer()
e_words = ["wait", "waiting", "waited", "waits"]
for w in e_words:
    print(f"Stem of '{w}' is '{ps.stem(w)}'")

# 5. Lemmatization
print("\n--- Lemmatization ---")
wordnet_lemmatizer = WordNetLemmatizer()
lem_text = "studies studying cries cry"
lem_tokens = word_tokenize(lem_text)
for w in lem_tokens:
    print(f"Lemma for '{w}' is '{wordnet_lemmatizer.lemmatize(w)}'")

# 6. POS Tagging
print("\n--- POS Tagging ---")
data = "The pink sweater fit her perfectly"
words = word_tokenize(data)
for word in words:
    # Passing word as a list to pos_tag
    print(nltk.pos_tag([word]))






import pandas as pd
import math

documentA = 'Jupiter is the largest Planet'
documentB = 'Mars is the fourth planet from the Sun'

# Create Bag of Words (BoW)
bagOfWordsA = documentA.split(' ')
bagOfWordsB = documentB.split(' ')

# Create Collection of Unique words
uniqueWords = set(bagOfWordsA).union(set(bagOfWordsB))

# Create a dictionary of words and their occurrence
numOfWordsA = dict.fromkeys(uniqueWords, 0)
for word in bagOfWordsA:
    numOfWordsA[word] += 1

numOfWordsB = dict.fromkeys(uniqueWords, 0)
for word in bagOfWordsB:
    numOfWordsB[word] += 1

# Function to compute Term Frequency (TF)
def computeTF(wordDict, bagOfWords):
    tfDict = {}
    bagOfWordsCount = len(bagOfWords)
    for word, count in wordDict.items():
        tfDict[word] = count / float(bagOfWordsCount)
    return tfDict

tfA = computeTF(numOfWordsA, bagOfWordsA)
tfB = computeTF(numOfWordsB, bagOfWordsB)

# Function to compute Inverse Document Frequency (IDF)
def computeIDF(documents):
    N = len(documents)
    idfDict = dict.fromkeys(documents[0].keys(), 0)
    for document in documents:
        for word, val in document.items():
            if val > 0:
                idfDict[word] += 1
    for word, val in idfDict.items():
        idfDict[word] = math.log(N / float(val))
    return idfDict

idfs = computeIDF([numOfWordsA, numOfWordsB])

# Function to compute TF-IDF
def computeTFIDF(tfBagOfWords, idfs):
    tfidf = {}
    for word, val in tfBagOfWords.items():
        tfidf[word] = val * idfs[word]
    return tfidf

tfidfA = computeTFIDF(tfA, idfs)
tfidfB = computeTFIDF(tfB, idfs)

# Display results in a Pandas DataFrame
df = pd.DataFrame([tfidfA, tfidfB], index=["DocumentA", "DocumentB"])
print("TF-IDF Representation:")
print(df)