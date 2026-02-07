import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Loading data
df = pd.read_csv("customer_support_tickets.csv")
df["Ticket Description"] = df["Ticket Description"].str.lower()
df["Ticket Description"] = df["Ticket Description"].str.replace(r"[^\w\s]", "")

# tokenizing
stop_words = set(stopwords.words("english"))


def tokenize(text):
    if isinstance(text, str):
        word_tokens = word_tokenize(text)
        filtered_sentence = [w for w in word_tokens if not w in stop_words]
        return " ".join(filtered_sentence)
    return text


df["Cleaned Description"] = df["Ticket Description"].apply(tokenize)
print("\nAfter Tokenization and Stop Word Removal:")
print(df[["Ticket ID", "Cleaned Description"]].head())

# TF-IDF Vectorization
tfidf_vectorizer = TfidfVectorizer(max_features=1500)
X = tfidf_vectorizer.fit_transform(df['Cleaned Description'].astype(str))

# Display the shape of the TF-IDF matrix
print("\nShape of TF-IDF matrix:", X.shape)

# Assuming 'Ticket Type' and 'Ticket Priority' are the target columns
# Inspect unique values and their counts
print("\nUnique values and counts for 'Ticket Type':")
print(df['Ticket Type'].value_counts())

print("\nUnique values and counts for 'Ticket Priority':")
print(df['Ticket Priority'].value_counts())

# Encode target variables
le_category = LabelEncoder()
y_category = le_category.fit_transform(df['Ticket Type'])

le_priority = LabelEncoder()
y_priority = le_priority.fit_transform(df['Ticket Priority'])

print("\nEncoded 'Ticket Type' (first 5):", y_category[:5])
print("Encoded 'Ticket Priority' (first 5):", y_priority[:5])

# Split data for Category Prediction
X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(X, y_category, test_size=0.2, random_state=42)

# Train Logistic Regression Model for Category
model_category = LogisticRegression(max_iter=1000)
model_category.fit(X_train_cat, y_train_cat)
y_pred_cat = model_category.predict(X_test_cat)

print("\n--- Category Prediction Model Performance ---")
print("Accuracy:", accuracy_score(y_test_cat, y_pred_cat))
print("Classification Report:\n", classification_report(y_test_cat, y_pred_cat, target_names=le_category.classes_))


# Split data for Priority Prediction
X_train_prio, X_test_prio, y_train_prio, y_test_prio = train_test_split(X, y_priority, test_size=0.2, random_state=42)

# Train Logistic Regression Model for Priority
model_priority = LogisticRegression(max_iter=1000)
model_priority.fit(X_train_prio, y_train_prio)
y_pred_prio = model_priority.predict(X_test_prio)

print("\n--- Priority Prediction Model Performance ---")
print("Accuracy:", accuracy_score(y_test_prio, y_pred_prio))
print("Classification Report:\n", classification_report(y_test_prio, y_pred_prio, target_names=le_priority.classes_))

