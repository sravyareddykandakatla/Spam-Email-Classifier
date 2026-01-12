# import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("emails.csv")

# Features (all columns except label)
X = data.drop(columns=['Email No.', 'Prediction'])

# Target
y = data['Prediction']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Predict New Email
feature_words = X.columns

def email_to_dataframe(email_text):
    email_text = email_text.lower()
    email_text = re.sub('[^a-zA-Z]', ' ', email_text)
    words = email_text.split()

    vector = np.zeros(len(feature_words))

    for i, word in enumerate(feature_words):
        vector[i] = words.count(word)

    return pd.DataFrame([vector], columns=feature_words)

# Test email
new_email = "Congratulations! You have won a free lottery prize. Click here now"

email_df = email_to_dataframe(new_email)

prediction = model.predict(email_df)

if prediction[0] == 1:
    print("🚫 This email is SPAM")
else:
    print("✅ This email is NOT SPAM ")
