import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="Gmail Recognition App", layout="wide")

st.title("📧 Gmail Recognition ML App")
st.write("Classify emails as **Company**, **Fake**, **Student**, or **Working** based on their content!")

uploaded_file = st.file_uploader("Upload your Gmail Dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("📄 Preview of Uploaded Data")
    st.dataframe(df.head())

    # --- Feature Engineering ---
    df["domain"] = df["email"].apply(lambda x: x.split('@')[-1] if '@' in x else "unknown")
    df["tld"] = df["domain"].apply(lambda x: x.split('.')[-1])
    df["is_free"] = df["domain"].apply(lambda x: 1 if any(d in x for d in ["gmail", "yahoo", "outlook", "hotmail"]) else 0)
    df["is_edu"] = df["domain"].apply(lambda x: 1 if x.endswith(".edu") else 0)
    df["contains_keyword"] = df["email"].apply(lambda x: 1 if any(k in x.lower() for k in ["student", "work", "info", "hr", "job"]) else 0)
    df["subject_len"] = df["subject"].apply(len)
    df["body_len"] = df["body"].apply(len)
    df["digit_count"] = df["email"].apply(lambda x: sum(c.isdigit() for c in x))
    df["special_count"] = df["email"].apply(lambda x: sum(not c.isalnum() for c in x))

    X = df[['email', 'domain', 'tld', 'is_free', 'is_edu', 'contains_keyword',
             'subject', 'body', 'subject_len', 'body_len', 'digit_count', 'special_count']]
    y = df['label']

    # --- Split data ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Preprocessing ---
    num_cols = ['subject_len', 'body_len', 'digit_count', 'special_count']
    cat_cols = ['domain', 'tld', 'is_free', 'is_edu', 'contains_keyword']

    num_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    cat_transformer = Pipeline(steps=[('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    tfidf_subject = TfidfVectorizer(max_features=200, stop_words='english')
    tfidf_body = TfidfVectorizer(max_features=500, stop_words='english')

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols),
        ('subject_tfidf', tfidf_subject, 'subject'),
        ('body_tfidf', tfidf_body, 'body')
    ])

    # --- Model ---
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=150, random_state=42))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    st.success(f"✅ Model Trained Successfully with Accuracy: **{round(acc * 100, 2)}%**")

    # --- Graphs ---
    st.subheader("📊 Visualization")

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Email Category Distribution")
        fig1, ax1 = plt.subplots()
        sns.countplot(data=df, x='label', hue='label', legend=False, palette='viridis', ax=ax1)
        plt.xticks(rotation=30)
        st.pyplot(fig1)

    with col2:
        st.write("### Feature Importance")
        feat_imp = pd.DataFrame({
            'Feature': num_cols,
            'Importance': model.named_steps['classifier'].feature_importances_[:len(num_cols)]
        })
        fig2, ax2 = plt.subplots()
        sns.barplot(data=feat_imp, x='Importance', y='Feature', hue='Feature', legend=False, palette='mako', ax=ax2)
        st.pyplot(fig2)

    # --- Custom Email Test ---
    st.subheader("🔍 Test a Custom Email")
    email = st.text_input("Enter email address", "student123@gmail.com")
    subject = st.text_input("Enter email subject", "Project submission")
    body = st.text_area("Enter email body", "Hello sir, submitting my project file.")

    if st.button("Predict Email Type"):
        sample = pd.DataFrame([{
            'email': email,
            'domain': email.split('@')[-1] if '@' in email else "unknown",
            'tld': email.split('.')[-1],
            'is_free': 1 if any(d in email for d in ["gmail", "yahoo", "outlook", "hotmail"]) else 0,
            'is_edu': 1 if email.endswith(".edu") else 0,
            'contains_keyword': 1 if any(k in email.lower() for k in ["student", "work", "info", "hr", "job"]) else 0,
            'subject': subject,
            'body': body,
            'subject_len': len(subject),
            'body_len': len(body),
            'digit_count': sum(c.isdigit() for c in email),
            'special_count': sum(not c.isalnum() for c in email)
        }])

        pred = model.predict(sample)
        st.info(f"🔹 Predicted Email Category: **{pred[0].upper()}**")

else:
    st.warning("📂 Please upload a CSV file to begin.")
