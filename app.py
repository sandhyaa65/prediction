import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, recall_score, accuracy_score, precision_score

st.set_page_config(page_title="Auto Churn Model Builder", page_icon="📊", layout="wide")

st.title("Auto Churn Model Builder")

file = st.sidebar.file_uploader("CSV file upload karo", type=["csv"])

if file is not None:
    df = pd.read_csv(file)

    st.subheader("Poora dataset")
    st.dataframe(df)

    st.subheader("Rows aur Columns")
    st.write("Rows:", df.shape[0], "| Columns:", df.shape[1])

    st.subheader("Column ke data types")
    st.write(df.dtypes.astype(str))

    st.subheader("Missing values")
    st.write(df.isnull().sum())

    st.subheader("Duplicate rows")
    st.write(df.duplicated().sum())

    st.subheader("Har column me kitni alag values")
    st.write(df.nunique())

    st.subheader("Numbers ka summary")
    st.write(df.describe())

    st.subheader("Target column")
    target = st.selectbox(
        "Target column chuno (jo predict karna hai)",
        df.columns,
        index=len(df.columns) - 1,
    )
    st.write(df[target].value_counts())

    # ---------- Step 2: Auto Cleaning ----------
    st.header("Step 2: Auto Cleaning")

    if df[target].nunique() != 2:
        st.error("Target column me exactly 2 values honi chahiye (jaise Yes/No). Doosra column chuno.")
        st.stop()

    values = sorted(df[target].dropna().astype(str).unique())
    positive = st.selectbox("Kaunsi value ka matlab 'churn' (1) hai?", values, index=1)

    clean = df.copy()
    log = []

    before = len(clean)
    clean = clean.dropna(subset=[target])
    if len(clean) < before:
        log.append(f"{before - len(clean)} rows hatayi, kyunki target khali tha")

    before = len(clean)
    clean = clean.drop_duplicates()
    log.append(f"{before - len(clean)} duplicate rows hatayi")

    id_cols = [
        c for c in clean.columns
        if c != target and clean[c].nunique() == len(clean) and clean[c].dtype != "float64"
    ]
    clean = clean.drop(columns=id_cols)
    if id_cols:
        log.append(f"ID columns hataye: {id_cols}")

    for c in clean.columns:
        if c != target and not pd.api.types.is_numeric_dtype(clean[c]):
            converted = pd.to_numeric(clean[c], errors="coerce")
            if converted.notna().sum() >= 0.9 * clean[c].notna().sum():
                clean[c] = converted
                log.append(f"'{c}' text se number me badla")

    for c in clean.columns:
        if c == target:
            continue
        n_missing = int(clean[c].isnull().sum())
        if n_missing > 0:
            if pd.api.types.is_numeric_dtype(clean[c]):
                clean[c] = clean[c].fillna(clean[c].median())
                log.append(f"'{c}' ki {n_missing} khali values median se bhari")
            else:
                clean[c] = clean[c].fillna(clean[c].mode()[0])
                log.append(f"'{c}' ki {n_missing} khali values sabse common value se bhari")

    clean[target] = (clean[target].astype(str) == positive).astype(int)

    st.subheader("Cleaning me kya hua")
    for line in log:
        st.write("-", line)

    st.subheader("Cleaning ke baad")
    st.write("Rows:", clean.shape[0], "| Columns:", clean.shape[1])
    st.write("Khali values:", int(clean.isnull().sum().sum()))
    st.write(clean[target].value_counts())
    st.dataframe(clean.head())
    
            # ---------- Dashboard ----------
    st.header("Dashboard")

    feature_cols = [c for c in clean.columns if c != target]

    st.sidebar.header("Filters")
    filter_cols = st.sidebar.multiselect("Kin columns par filter lagana hai?", feature_cols)

    view = clean.copy()
    for col in filter_cols:
        if pd.api.types.is_numeric_dtype(clean[col]) and clean[col].nunique() > 10:
            lo, hi = float(clean[col].min()), float(clean[col].max())
            low, high = st.sidebar.slider(col, lo, hi, (lo, hi))
            view = view[view[col].between(low, high)]
        else:
            options = sorted(clean[col].astype(str).unique())
            picked = st.sidebar.multiselect(col, options, default=options)
            view = view[view[col].astype(str).isin(picked)]

    st.caption(f"Filter ke baad customers: {len(view):,} / {len(clean):,}")

    if len(view) == 0:
        st.warning("Filter ke baad koi customer nahi bacha. Filter dheela karo.")
    else:
        total_customers = len(view)
        churned = int(view[target].sum())
        churn_rate = churned / total_customers

        k1, k2, k3 = st.columns(3)
        k1.metric("Total customers", f"{total_customers:,}")
        k2.metric("Churned customers", f"{churned:,}")
        k3.metric("Churn rate", f"{churn_rate:.1%}")

        chosen = st.selectbox("Kis column ke hisaab se churn rate dekhni hai?", feature_cols)

        if pd.api.types.is_numeric_dtype(view[chosen]) and view[chosen].nunique() > 10:
            groups = pd.qcut(view[chosen], q=10, duplicates="drop")
            rate = view.groupby(groups, observed=True)[target].mean() * 100
            rate.index = [f"{i + 1:02d}: {iv}" for i, iv in enumerate(rate.index)]
        else:
            rate = view.groupby(view[chosen].astype(str))[target].mean() * 100

        st.subheader(f"{chosen} ke hisaab se Churn rate (%)")
        st.bar_chart(rate.round(1))

    # ---------- Step 3: Model Training ----------
    st.header("Step 3: Model Training")

    X = clean.drop(columns=[target])
    y = clean[target]
    X = pd.get_dummies(X, drop_first=True)

    st.write("Model ko milne wale columns:", X.shape[1])

    if st.button("Model train karo"):
        x_train, x_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        x_train_s = scaler.fit_transform(x_train)
        x_test_s = scaler.transform(x_test)

        model = LogisticRegression(max_iter=1000, class_weight="balanced")
        model.fit(x_train_s, y_train)

        y_pred = model.predict(x_test_s)

        st.subheader("Result")
        st.write("Train rows:", x_train.shape[0], "| Test rows:", x_test.shape[0])

        cm = confusion_matrix(y_test, y_pred)
        st.write("Confusion matrix:")
        st.write(cm)

        c1, c2, c3 = st.columns(3)
        c1.metric("Recall (jaane wale pakde)", round(recall_score(y_test, y_pred), 3))
        c2.metric("Precision", round(precision_score(y_test, y_pred), 3))
        c3.metric("Accuracy", round(accuracy_score(y_test, y_pred), 3))

    # ---------- Step 4: Model Comparison ----------
    st.header("Step 4: Model Comparison")

    if st.button("Dono model compare karo"):
        x_train, x_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        x_train_s = scaler.fit_transform(x_train)
        x_test_s = scaler.transform(x_test)

        lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        lr.fit(x_train_s, y_train)
        lr_pred = lr.predict(x_test_s)

        rf = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        )
        rf.fit(x_train, y_train)
        rf_pred = rf.predict(x_test)

        results = pd.DataFrame({
            "Model": ["Logistic Regression (balanced)", "Random Forest (balanced)"],
            "Recall": [recall_score(y_test, lr_pred), recall_score(y_test, rf_pred)],
            "Precision": [precision_score(y_test, lr_pred), precision_score(y_test, rf_pred)],
            "Accuracy": [accuracy_score(y_test, lr_pred), accuracy_score(y_test, rf_pred)],
        }).round(3)

        st.dataframe(results)

        best = results.loc[results["Recall"].idxmax(), "Model"]
        st.success(f"Recall ke hisaab se best model: {best}")
else:
    st.info("Left side bar se CSV file upload karo.")
