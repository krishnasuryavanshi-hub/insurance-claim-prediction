import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import plotly.express as px

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(page_title="Insurance Claim Prediction", layout="wide")

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.title("🚑 Insurance Claim Prediction")
st.sidebar.markdown("""
**Instructions:**   
1. Upload your dataset (CSV).  
2. Preprocess and clean the data.  
3. Train a Decision Tree or Random Forest model.  
4. Enter new policy details to predict claims.  
5. Explore visualizations of your dataset.
""")
page = st.sidebar.radio("Navigation", ["Upload Dataset", "Train Model", "Predict", "Visualize Data"])

# ----------------------------
# 1️⃣ Upload Dataset
# ----------------------------
if page == "Upload Dataset":
    st.header("Step 1: Upload Dataset")
    uploaded_file = st.file_uploader("Choose CSV file", type="csv")
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Dataset Preview:")
        st.dataframe(df.head())
        st.session_state['df'] = df  # save dataset

# ----------------------------
# 2️⃣ Train Model
# ----------------------------
elif page == "Train Model":
    st.header("Step 2: Train Model")
    
    if 'df' in st.session_state:
        df = st.session_state['df']
        target_col = st.selectbox("Select Target Column", df.columns)
        X = df.drop(target_col, axis=1)
        y = df[target_col]

        test_size = st.slider("Test Data Size (%)", 10, 50, 20)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42)

        model_type = st.selectbox("Choose Model", ["Random Forest", "Decision Tree"])
        
        if st.button("Train Model"):
            # Encode categorical features
            label_encoders = {}
            for col in X.select_dtypes(include='object').columns:
                le = LabelEncoder()
                X_train[col] = le.fit_transform(X_train[col].astype(str))
                X_test[col] = le.transform(X_test[col].astype(str))
                label_encoders[col] = le

            if model_type == "Random Forest":
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                model = DecisionTreeClassifier(random_state=42)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            st.success(f"{model_type} trained successfully! Accuracy: {acc:.2f}")

            # Save model and encoders
            st.session_state['model'] = model
            st.session_state['label_encoders'] = label_encoders
            st.session_state['features'] = X.columns.tolist()

    else:
        st.warning("Please upload a dataset first.")

# ----------------------------
# 3️⃣ Predict
# ----------------------------
elif page == "Predict":
    st.header("Step 3: Predict New Data")
    if 'model' in st.session_state:
        st.write("Enter new policyholder details:")

        user_input = {}
        df = st.session_state['df']

        # Dynamic inputs for features
        for feature in st.session_state['features']:
            if feature in df.select_dtypes(include=np.number).columns:
                min_val = float(df[feature].min())
                max_val = float(df[feature].max())
                mean_val = float(df[feature].mean())
                user_input[feature] = st.slider(feature, min_val, max_val, mean_val)
            else:
                options = df[feature].astype(str).unique().tolist()
                user_input[feature] = st.selectbox(feature, options)

        if st.button("Predict"):
            input_df = pd.DataFrame([user_input])
            # Encode categorical
            for col, le in st.session_state['label_encoders'].items():
                if col in input_df.columns:
                    input_df[col] = le.transform(input_df[col].astype(str))
            prediction = st.session_state['model'].predict(input_df)
            st.write("✅ Prediction:", "Claim will occur" if prediction[0]==1 else "No claim")
    else:
        st.warning("Please train a model first.")

# ----------------------------
# 4️⃣ Visualize Data with Dynamic Predictions
# ----------------------------
elif page == "Visualize Data":
    st.header("Step 4: Interactive Visualizations (Dynamic with Predictions)")
    
    if 'df' in st.session_state:
        df = st.session_state['df'].copy()
        numeric_cols = df.select_dtypes(include=np.number).columns
        categorical_cols = df.select_dtypes(include='object').columns

        # Add predicted claim column if model exists
        if 'model' in st.session_state:
            model = st.session_state['model']
            le_dict = st.session_state['label_encoders']
            features = st.session_state['features']

            X_full = df[features].copy()
            for col, le in le_dict.items():
                if col in X_full.columns:
                    X_full[col] = le.transform(X_full[col].astype(str))
            df['Predicted_Claim'] = model.predict(X_full)
        else:
            df['Predicted_Claim'] = np.nan

        # -------------------------
        # Histograms (Inline)
        # -------------------------
        st.subheader("📊 Histograms")
        n_cols = min(3, len(numeric_cols))
        col_chunks = [numeric_cols[i:i+n_cols] for i in range(0, len(numeric_cols), n_cols)]
        for chunk in col_chunks:
            cols = st.columns(len(chunk))
            for idx, col_name in enumerate(chunk):
                fig = px.histogram(df, x=col_name, nbins=20, color=col_name, title=col_name)
                fig.update_layout(showlegend=False, height=300)
                cols[idx].plotly_chart(fig, use_container_width=True)

        # -------------------------
        # Pie Chart for Predicted Claim
        # -------------------------
        st.subheader("🥧 Predicted Claim Distribution")
        if 'Predicted_Claim' in df.columns and df['Predicted_Claim'].notna().any():
            pie_data = df['Predicted_Claim'].value_counts().reset_index()
            pie_data.columns = ['Predicted_Claim', 'Count']
            fig = px.pie(pie_data, names='Predicted_Claim', values='Count',
                         color='Predicted_Claim', color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No predicted claim data yet. Train a model first.")

        # -------------------------
        # Line Chart for numeric trend
        # -------------------------
        if len(numeric_cols) >= 1:
            st.subheader("📈 Line Chart")
            line_col = st.selectbox("Select numeric column for Line Chart", numeric_cols)
            fig = px.line(df.reset_index(), x='index', y=line_col, color='Predicted_Claim',
                          title=f"{line_col} Trend Colored by Prediction",
                          color_discrete_sequence=px.colors.qualitative.Bold)
            st.plotly_chart(fig, use_container_width=True)

        # -------------------------
        # Interactive 3D Scatter Plot Colored by Prediction
        # -------------------------
        if len(numeric_cols) >= 3:
            st.subheader("🟢 3D Scatter Plot Colored by Predicted Claim")
            col1 = st.selectbox("X-axis (3D)", numeric_cols, index=0)
            col2 = st.selectbox("Y-axis (3D)", numeric_cols, index=1)
            col3 = st.selectbox("Z-axis (3D)", numeric_cols, index=2)

            fig = px.scatter_3d(df, x=col1, y=col2, z=col3,
                                color='Predicted_Claim', size_max=10, opacity=0.7,
                                color_discrete_sequence=px.colors.qualitative.Vivid)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Need at least 3 numeric columns for 3D scatter plot.")

    else:
        st.warning("Please upload a dataset first.")