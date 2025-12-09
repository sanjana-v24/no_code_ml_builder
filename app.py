import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score


st.set_page_config(layout="wide")

st.title("No-Code ML Pipeline Builder")

st.header("1. Dataset Upload")

uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "excel"])

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.session_state.df = df
        st.success("File uploaded successfully!")
        st.write("Dataset Information:")
        st.write(f"Rows: {df.shape[0]}")
        st.write(f"Columns: {df.shape[1]}")
        st.write("Column Names:")
        st.write(list(df.columns))
        st.write("Data Preview:")
        st.dataframe(df.head())

        # --- Pipeline Steps ---
        st.header("2. Missing Value Handling")
        imputation_method = st.selectbox(
            "Select a method to handle missing values:",
            ["None", "Drop Rows with Missing Values", "Fill with Mean (Numeric) / Mode (Categorical)"]
        )
        st.session_state.imputation_method = imputation_method

        st.header("3. Select Target Variable")
        if 'df' in st.session_state:
            target_variable = st.selectbox(
                "Select the target variable (the column you want to predict):", 
                st.session_state.df.columns,
                key='target_select'
            )
            st.session_state.target_variable = target_variable
            
            # --- Task Type Detection ---
            target_col = st.session_state.df[target_variable]
            if pd.api.types.is_numeric_dtype(target_col) and target_col.nunique() > 15:
                task_type = "Regression"
            else:
                task_type = "Classification"
            
            st.session_state.task_type = task_type
            st.info(f"**Task Detected:** Based on your target variable, this is a **{task_type}** problem.")

            # --- Dynamic UI based on Task Type ---
            st.header("4. Data Preprocessing (Scaling)")
            preprocessing_method = st.selectbox("Select a scaling method:", ["None", "Standardization", "Normalization"])
            st.session_state.preprocessing_method = preprocessing_method
            
            st.header("5. Train–Test Split")
            split_ratio = st.slider("Select the train-test split ratio:", 10, 90, 80)
            st.session_state.split_ratio = split_ratio
            st.write(f"Train: {split_ratio}%, Test: {100-split_ratio}%")

            st.header("6. Model Selection")
            if task_type == "Classification":
                model_options = ["Logistic Regression", "Decision Tree Classifier"]
            else: # Regression
                model_options = ["Linear Regression", "Decision Tree Regressor"]
            
            model_name = st.selectbox("Select a model:", model_options)
            st.session_state.model_name = model_name

            st.header("7. Run Pipeline")
            if st.button("Train Model and Show Results"):
                with st.spinner("Running pipeline..."):
                    df_processed = st.session_state.df.copy()
                    
                    # --- 1. Imputation ---
                    st.write("---")
                    st.write("#### Pipeline Log")
                    if st.session_state.imputation_method == "Drop Rows with Missing Values":
                        rows_before = len(df_processed)
                        df_processed.dropna(inplace=True)
                        rows_after = len(df_processed)
                        st.write(f"Missing Value Handling: Dropped {rows_before - rows_after} rows.")
                    elif st.session_state.imputation_method == "Fill with Mean (Numeric) / Mode (Categorical)":
                        filled_cells = 0
                        for col in df_processed.columns:
                            if df_processed[col].isnull().any():
                                if pd.api.types.is_numeric_dtype(df_processed[col]):
                                    fill_value = df_processed[col].mean()
                                    filled_cells += df_processed[col].isnull().sum()
                                    df_processed[col].fillna(fill_value, inplace=True)
                                else:
                                    fill_value = df_processed[col].mode()[0]
                                    filled_cells += df_processed[col].isnull().sum()
                                    df_processed[col].fillna(fill_value, inplace=True)
                        st.write(f"Missing Value Handling: Filled {filled_cells} missing cells.")
                    else:
                        st.write("Missing Value Handling: None applied.")

                    target = st.session_state.target_variable
                    X = df_processed.drop(columns=[target])
                    y = df_processed[target]

                    X = pd.get_dummies(X, drop_first=True)
                    st.session_state.feature_columns = X.columns

                    # --- 2. Scaling ---
                    if st.session_state.preprocessing_method != "None":
                        if st.session_state.preprocessing_method == "Standardization":
                            scaler = StandardScaler()
                        else: # Normalization
                            scaler = MinMaxScaler()
                        
                        numeric_cols = X.select_dtypes(include=np.number).columns
                        X_scaled = scaler.fit_transform(X[numeric_cols])
                        X[numeric_cols] = pd.DataFrame(X_scaled, columns=numeric_cols, index=X.index)
                        st.write("Data Scaling: Applied " + st.session_state.preprocessing_method)
                    
                    # --- 3. Split and Train ---
                    split_percent = st.session_state.split_ratio / 100.0
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=(1-split_percent), random_state=42)

                    models = {
                        "Logistic Regression": LogisticRegression(random_state=42),
                        "Decision Tree Classifier": DecisionTreeClassifier(random_state=42),
                        "Linear Regression": LinearRegression(),
                        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42)
                    }
                    model = models[st.session_state.model_name]
                    model.fit(X_train, y_train)
                    st.session_state.model = model
                    
                    y_pred = model.predict(X_test)
                    
                    results = {
                        "model": st.session_state.model_name,
                        "imputation": st.session_state.imputation_method,
                        "preprocessing": st.session_state.preprocessing_method,
                        "split_ratio": st.session_state.split_ratio,
                        "task_type": task_type
                    }

                    if task_type == "Classification":
                        results["accuracy"] = accuracy_score(y_test, y_pred)
                    else: # Regression
                        results["r2"] = r2_score(y_test, y_pred)
                        results["mse"] = mean_squared_error(y_test, y_pred)
                    
                    st.session_state.results = results
                
                st.write("---")
                st.subheader("Model Output & Results")
                st.success(f"Pipeline completed successfully!")

                if st.session_state.results['task_type'] == "Classification":
                    st.metric(label="Model Accuracy", value=f"{st.session_state.results['accuracy']:.2%}")
                else:
                    st.metric(label="R-squared (R²)", value=f"{st.session_state.results['r2']:.4f}")
                    st.metric(label="Mean Squared Error (MSE)", value=f"{st.session_state.results['mse']:.4f}")

                st.write("### Run Details")
                st.write(f"**Task Type:** {st.session_state.results['task_type']}")
                st.write(f"**Missing Value Handling:** {st.session_state.results['imputation']}")
                st.write(f"**Data Scaling:** {st.session_state.results['preprocessing']}")
                st.write(f"**Model:** {st.session_state.results['model']}")
                st.write(f"**Train-Test Split:** {st.session_state.results['split_ratio']}-{100-st.session_state.results['split_ratio']}")

    except Exception as e:
        st.error(f"An error occurred during the pipeline execution: {e}")
        st.exception(e)
