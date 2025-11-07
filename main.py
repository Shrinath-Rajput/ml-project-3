# ============================================
# Gmail Recognition ML Project with Visualizations
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ===============================
# 1. Load Dataset
# ===============================
df = pd.read_csv("emails_synthetic.csv")

# ===============================
# 2. Feature Engineering
# ===============================
df["domain"] = df["email"].apply(lambda x: x.split('@')[-1] if '@' in x else "unknown")
df["tld"] = df["domain"].apply(lambda x: x.split('.')[-1])
df["is_free"] = df["domain"].apply(lambda x: 1 if any(d in x for d in ["gmail", "yahoo", "outlook", "hotmail"]) else 0)
df["is_edu"] = df["domain"].apply(lambda x: 1 if x.endswith(".edu") else 0)
df["contains_keyword"] = df["email"].apply(lambda x: 1 if any(k in x.lower() for k in ["student", "work", "info", "hr", "job"]) else 0)
df["subject_len"] = df["subject"].apply(len)
df["body_len"] = df["body"].apply(len)
df["digit_count"] = df["email"].apply(lambda x: sum(c.isdigit() for c in x))
df["special_count"] = df["email"].apply(lambda x: sum(not c.isalnum() for c in x))

# ===============================
# 3. Define Features and Labels
# ===============================
X = df[['email', 'domain', 'tld', 'is_free', 'is_edu', 'contains_keyword',
         'subject', 'body', 'subject_len', 'body_len', 'digit_count', 'special_count']]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ===============================
# 4. Preprocessing
# ===============================
num_cols = ['subject_len', 'body_len', 'digit_count', 'special_count']
cat_cols = ['domain', 'tld', 'is_free', 'is_edu', 'contains_keyword']

num_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

tfidf_subject = TfidfVectorizer(max_features=200, stop_words='english')
tfidf_body = TfidfVectorizer(max_features=500, stop_words='english')

preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, num_cols),
    ('cat', cat_transformer, cat_cols),
    ('subject_tfidf', tfidf_subject, 'subject'),
    ('body_tfidf', tfidf_body, 'body')
])

# ===============================
# 5. Build and Train Model
# ===============================
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=150, random_state=42))
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ===============================
# 6. Evaluation
# ===============================
acc = accuracy_score(y_test, y_pred)
print("✅ Accuracy:", round(acc, 2))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ===============================
# 7. Visualizations
# ===============================

# --- Label Distribution ---
plt.figure(figsize=(6, 4))
sns.countplot(x='label', data=df, palette='viridis')
plt.title("Email Label Distribution")
plt.xlabel("Email Type")
plt.ylabel("Count")
plt.show()

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# --- Feature Importance (Top 10) ---
# RandomForest feature importances (only numeric features shown)
rf = model.named_steps['classifier']
num_feature_names = num_cols + cat_cols
importance = rf.feature_importances_[:len(num_feature_names)]

feat_imp = pd.DataFrame({'Feature': num_feature_names, 'Importance': importance})
feat_imp = feat_imp.sort_values(by='Importance', ascending=False).head(10)

plt.figure(figsize=(8, 5))
sns.barplot(data=feat_imp, x='Importance', y='Feature', palette='mako')
plt.title("Top 10 Important Features")
plt.show()

# ===============================
# 8. Test on Custom Input
# ===============================
sample = pd.DataFrame([{
    'email': 'student123@gmail.com',
    'local': 'student123',
    'domain': 'gmail.com',
    'subject': 'Assignment submission for project',
    'body': 'Hello sir, submitting my project report.',
    'label': 'unknown'
}])

sample["tld"] = sample["domain"].apply(lambda x: x.split('.')[-1])
sample["is_free"] = sample["domain"].apply(lambda x: 1 if any(d in x for d in ["gmail", "yahoo", "outlook", "hotmail"]) else 0)
sample["is_edu"] = sample["domain"].apply(lambda x: 1 if x.endswith(".edu") else 0)
sample["contains_keyword"] = sample["email"].apply(lambda x: 1 if any(k in x.lower() for k in ["student", "work", "info", "hr", "job"]) else 0)
sample["subject_len"] = sample["subject"].apply(len)
sample["body_len"] = sample["body"].apply(len)
sample["digit_count"] = sample["email"].apply(lambda x: sum(c.isdigit() for c in x))
sample["special_count"] = sample["email"].apply(lambda x: sum(not c.isalnum() for c in x))

sample = sample[['email', 'domain', 'tld', 'is_free', 'is_edu', 'contains_keyword',
                 'subject', 'body', 'subject_len', 'body_len', 'digit_count', 'special_count']]

pred = model.predict(sample)
print(f"\n🔹 Predicted Category for custom email: {pred[0]}")
