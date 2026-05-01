import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestRegressor

# Example Dataset: Title and its 'Engagement Score' (0-100)
data = {
    'title': ["How to learn AI", "Top 10 ML tricks", "AI is the future", "Data Science 101"],
    'score': [45, 88, 72, 30]
}
df = pd.DataFrame(data)

# 1. Vectorize the titles
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['title'])
y = df['score']

# 2. Train a Regressor
regressor = RandomForestRegressor(n_estimators=100)
regressor.fit(X, y)

# 3. Predict Score for a new title
test_title = ["10 Amazing Ways to Learn AI"]
test_vec = vectorizer.transform(test_title)
predicted_score = regressor.predict(test_vec)

print(f"Predicted Engagement Score: {predicted_score[0]:.2f}/100")