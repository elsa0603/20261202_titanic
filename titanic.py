"""使用隨機森林預測 Titanic 乘客生存機率的 Streamlit 範例。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "titanic_clean.csv"
NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@st.cache_resource
def train_model(data_path: str) -> Pipeline:
    """讀取清理後 CSV，建立前處理與隨機森林模型。"""
    data = pd.read_csv(data_path)
    x_train = data[FEATURES]
    y_train = data["survived"]

    # 數值欄位以中位數補值；類別欄位以眾數補值後進行獨熱編碼。
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


st.set_page_config(page_title="Titanic 生存預測666", page_icon="🚢")
st.title("🚢 Titanic 生存預測")
st.write("輸入乘客資料，使用隨機森林模型預測生存結果。")

if not DATA_FILE.exists():
    st.error("找不到 titanic_clean.csv。請先執行：python preprocess.py")
    st.stop()

try:
    model = train_model(str(DATA_FILE))
except Exception as error:
    st.error(f"讀取資料或訓練模型時發生錯誤：{error}")
    st.stop()

st.subheader("乘客資料")
with st.form("passenger_form"):
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("船票艙等", [1, 2, 3], format_func=lambda value: f"{value} 等艙")
        sex = st.selectbox("性別", ["female", "male"], format_func=lambda value: "女性" if value == "female" else "男性")
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("船票費用", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
    with col2:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        embarked = st.selectbox(
            "登船港口",
            ["S", "C", "Q"],
            format_func=lambda value: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[value],
        )
    submitted = st.form_submit_button("預測生存結果", type="primary")

if submitted:
    # 輸入欄位名稱與訓練資料保持一致，供同一個模型流程預測。
    passenger = pd.DataFrame(
        [
            {
                "pclass": pclass,
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": fare,
                "sex": sex,
                "embarked": embarked,
            }
        ]
    )
    prediction = int(model.predict(passenger)[0])
    survival_probability = float(model.predict_proba(passenger)[0][1])

    if prediction == 1:
        st.success(f"模型預測：較可能生存（生存機率 {survival_probability:.1%}）")
    else:
        st.info(f"模型預測：較可能未生存（生存機率 {survival_probability:.1%}）")
    st.caption("此範例僅供資料科學教學使用，預測結果不代表歷史個別乘客的確切命運。")
