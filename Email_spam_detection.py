# Email Spam Detection (Classification)
# pip install scikit-learn

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# 1. Dataset: Text emails and their corresponding labels
emails = [
    "Win money now",
    "Hello friend how are you",
    "Claim your free prize",
    "Let's meet tomorrow"
]

labels = [1, 0, 1, 0]  # 1 = spam, 0 = not spam (ham)

# 2. Text Vectorization: Converting text into numerical data
# This creates a matrix where each row is an email and each column is a word count
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# 3. Split the data into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2)

# 4. Initialize and Train the Naive Bayes Model
# Naive Bayes is highly effective for text classification based on word probability
model = MultinomialNB()
model.fit(X_train, y_train)

# 5. Predict on a new, unseen email
test_email_text = ["free money offer"]
test_email_vectorized = vectorizer.transform(test_email_text)
prediction = model.predict(test_email_vectorized)

print(f"Email content: '{test_email_text[0]}'")
print("Spam prediction:", "SPAM" if prediction[0] == 1 else "NOT SPAM")