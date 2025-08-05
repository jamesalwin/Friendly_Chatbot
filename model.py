import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load and inspect the CSV
data = pd.read_csv("friendly_chat_data.csv")
print("Loaded Columns:", data.columns.tolist())

# Rename based on your actual CSV columns
data.rename(columns={data.columns[0]: "pattern", data.columns[1]: "response"}, inplace=True)

# Vectorize the patterns
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["pattern"])

def get_bot_response(user_input):
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)

    idx = similarity.argmax()
    score = similarity[0, idx]

    if score < 0.3:
        return "Sorry, I didn’t understand that. Can you rephrase?"

    return data.iloc[idx]["response"]
