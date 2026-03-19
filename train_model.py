from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import joblib

df = pd.read_csv('historical_triage_data.csv')

features = df[['pain_level','heart_rate','age','temperature']]
Target = df['Priority']

x_train,x_test,y_train,y_test = train_test_split(features,Target, test_size=0.15)

print("[MODEL-LOG] Training the model")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train,y_train)

preds = model.predict(x_test)
accuracy = accuracy_score(y_test, preds)

print(f"[ML-LOG] 🎯 Model Accuracy: {accuracy * 100:.2f}%")
print("\n[ML-LOG] Detailed Classification Report:")
print(classification_report(y_test, preds))
model_filename = "triage_model_v1.pkl"
joblib.dump(model, model_filename)
print(f"\n[ML-LOG] 💾 Model successfully saved as {model_filename}")


