# Load the saved model and begin testing
import joblib
# Load trained model
model = joblib.load(
    'sentiment_logistic_regression.pkl'
)

# Test with new sentences
sentences = [
    # Product Reviews
    "This smartphone delivers outstanding performance, has an excellent camera, and offers great value for money.",
    "The laptop battery drains too quickly, and the device frequently overheats during normal usage.",
    "The washing machine comes with a 10kg capacity, multiple washing programmes and a two-year warranty.",

    # Service Reviews
    "The hotel staff were incredibly friendly, and the room service exceeded my expectations.",
    "I had a horrible experience with customer support because nobody bothered to resolve my complaint.",
    "The bank operates from Monday to Friday and provides online banking services to its customers.",

    # Company Shares
    "The company's strong financial performance and growing revenue make its shares an attractive BUY opportunity.",
    "The company is facing declining profits, increasing debt and weak market demand. Investors should SELL their shares.",
    "The company's financial performance remains stable, and investors are advised to HOLD their existing shares.",
    "The company reported revenue of RM500 million this quarter, compared with RM480 million in the previous quarter."
]

# Predict sentiment
predictions = model.predict(sentences)

# Display results
for sentence, sentiment in zip(sentences, predictions):
    print("\nSentence:", sentence)
    print("Predicted Sentiment:", sentiment)