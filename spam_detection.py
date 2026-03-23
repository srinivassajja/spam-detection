import pandas as pd
import string
import nltk

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download stopwords only once
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("spam.csv")

# Show first 5 rows
print("First 5 rows of dataset:")
print(df.head())

# Check dataset info
print("\nDataset Info:")
print(df.info())

# Check null values
print("\nNull values:")
print(df.isnull().sum())

# Convert labels into numbers
# ham = 0, spam = 1
df['label_num'] = df.label.map({'ham': 0, 'spam': 1})

# Text preprocessing function
def clean_text(text):
    text = str(text).lower()  # convert to lowercase
    text = ''.join([char for char in text if char not in string.punctuation])  # remove punctuation
    words = text.split()  # split into words
    words = [word for word in words if word not in stopwords.words('english')]  # remove stopwords
    return ' '.join(words)

# Apply cleaning
df['cleaned_message'] = df['message'].apply(clean_text)

print("\nCleaned data sample:")
print(df[['message', 'cleaned_message']].head())

# Features and target
X = df['cleaned_message']
y = df['label_num']

# Convert text into numerical form
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Custom prediction
while True:
    user_input = input("\nEnter a message to check (or type 'exit' to quit): ")
    if user_input.lower() == 'exit':
        print("Exiting program...")
        break

    cleaned_input = clean_text(user_input)
    input_vector = vectorizer.transform([cleaned_input])
    prediction = model.predict(input_vector)[0]

    if prediction == 1:
        print("Prediction: SPAM")
    else:
        print("Prediction: HAM")