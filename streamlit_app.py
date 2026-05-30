from pathlib import Path
import pickle

import joblib
import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"

FEATURES = [
    "DM_AGE",
    "PM_SBP",
    "PM_DBP",
    "PM_BMI",
    "PM_WC",
    "MH_NBMED",
    "DM_TDI",
    "LS_SMK",
]

FEATURE_LABELS = {
    "DM_AGE": "DM_AGE 年龄",
    "PM_SBP": "PM_SBP 收缩压",
    "PM_DBP": "PM_DBP 舒张压",
    "PM_BMI": "PM_BMI 身体质量指数",
    "PM_WC": "PM_WC 腰围",
    "MH_NBMED": "MH_NBMED 用药/病史指标",
    "DM_TDI": "DM_TDI Townsend 剥夺指数",
    "LS_SMK": "LS_SMK 吸烟状态",
}

DEFAULTS = {
    "DM_AGE": 50.0,
    "PM_SBP": 120.0,
    "PM_DBP": 80.0,
    "PM_BMI": 24.0,
    "PM_WC": 85.0,
    "MH_NBMED": 0.0,
    "DM_TDI": 0.0,
    "LS_SMK": 0.0,
}

INPUT_RANGES = {
    "DM_AGE": (18.0, 100.0, 1.0),
    "PM_SBP": (60.0, 260.0, 1.0),
    "PM_DBP": (30.0, 160.0, 1.0),
    "PM_BMI": (10.0, 60.0, 0.1),
    "PM_WC": (40.0, 180.0, 0.1),
    "MH_NBMED": (0.0, 20.0, 1.0),
    "DM_TDI": (-10.0, 20.0, 0.1),
    "LS_SMK": (0.0, 5.0, 1.0),
}

MODEL_CONFIG = {
    "女性模式": {
        "file": MODEL_DIR / "xgboost_model(3).pkl",
        "loader": "pickle",
        "model_name": "XGBoost",
    },
    "男性模式": {
        "file": MODEL_DIR / "logistic_model(3).pkl",
        "loader": "joblib",
        "model_name": "Logistic Regression",
    },
}


st.set_page_config(
    page_title="心血管疾病风险预测",
    page_icon="heart",
    layout="centered",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def load_model(mode: str):
    config = MODEL_CONFIG[mode]
    model_path = config["file"]
    if not model_path.exists():
        raise FileNotFoundError(f"未找到模型文件：{model_path}")

    if config["loader"] == "pickle":
        with model_path.open("rb") as file:
            return pickle.load(file)
    return joblib.load(model_path)


def predict_probability(model, values: dict[str, float]) -> float:
    row = [[values[name] for name in FEATURES]]
    if hasattr(model, "feature_names_in_"):
        data = pd.DataFrame(row, columns=FEATURES)
    else:
        data = np.asarray(row, dtype=float)

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(data)[0, 1]
    elif hasattr(model, "decision_function"):
        score = model.decision_function(data)[0]
        probability = 1 / (1 + np.exp(-score))
    else:
        prediction = model.predict(data)[0]
        probability = float(prediction)

    return float(np.clip(probability, 0, 1))


def risk_level(probability: float) -> tuple[str, str]:
    percent = probability * 100
    if percent < 5:
        return "较低风险", "#059669"
    if percent < 10:
        return "中等风险", "#f59e0b"
    if percent < 20:
        return "较高风险", "#f97316"
    return "高风险", "#dc2626"


st.markdown(
    """
    <style>
    .stApp {
        background: #f7f8fb;
        color: #243042;
        font-family: "Arial", "Microsoft YaHei", sans-serif;
    }
    .main .block-container {
        max-width: 900px;
        margin-top: 42px;
        margin-bottom: 42px;
        padding: 30px 32px 24px 32px;
        border: 5px solid #ff4f5f;
        background: #ffffff;
        box-shadow: 0 10px 30px rgba(36, 48, 66, 0.08);
    }
    .calculator-frame {
        display: contents;
    }
    .app-title {
        font-size: 25px;
        font-weight: 700;
        color: #374151;
        margin: 0 0 8px 0;
    }
    .app-subtitle {
        font-size: 14px;
        color: #667085;
        margin-bottom: 24px;
    }
    div[data-testid="stRadio"] label,
    div[data-testid="stNumberInput"] label {
        color: #1f2937;
        font-size: 16px;
        font-weight: 500;
    }
    .stButton > button {
        width: 210px;
        height: 54px;
        border-radius: 28px;
        border: 0;
        background: #211735;
        color: #ffffff;
        font-size: 17px;
        font-weight: 700;
    }
    .stButton > button:hover {
        background: #342254;
        color: #ffffff;
        border: 0;
    }
    .result-box {
        margin-top: 18px;
        padding-top: 14px;
    }
    .result-title {
        font-size: 23px;
        font-weight: 700;
        color: #374151;
        margin-bottom: 14px;
    }
    .risk-number {
        font-size: 42px;
        font-weight: 800;
        line-height: 1.1;
    }
    .risk-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0 6px;
        margin-top: 18px;
    }
    .risk-table th {
        text-align: center;
        color: #374151;
        font-weight: 700;
        padding-bottom: 2px;
    }
    .risk-table td {
        background: #eef0f2;
        padding: 8px 10px;
        color: #243042;
    }
    .risk-chip {
        width: 28px;
        min-width: 28px;
    }
    .footer-note {
        color: #667085;
        font-size: 13px;
        margin-top: 20px;
        line-height: 1.7;
    }
    @media (max-width: 640px) {
        .main .block-container {
            margin: 14px 8px;
            padding: 22px 16px;
            border-width: 4px;
        }
        .calculator-frame {
            display: contents;
        }
        .app-title {
            font-size: 21px;
        }
        .stButton > button {
            width: 100%;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="calculator-frame">', unsafe_allow_html=True)
st.markdown(
    '<div class="app-title">心血管疾病风险预测计算器</div>'
    '<div class="app-subtitle">请选择性别模式，输入 8 个指标后计算预测风险值。</div>',
    unsafe_allow_html=True,
)

mode = st.radio("性别模式", ["女性模式", "男性模式"], horizontal=True)
st.caption(f"当前模型：{MODEL_CONFIG[mode]['model_name']}")

values: dict[str, float] = {}
left, right = st.columns(2)
for index, feature in enumerate(FEATURES):
    col = left if index % 2 == 0 else right
    min_value, max_value, step = INPUT_RANGES[feature]
    with col:
        values[feature] = st.number_input(
            FEATURE_LABELS[feature],
            min_value=min_value,
            max_value=max_value,
            value=DEFAULTS[feature],
            step=step,
            format="%.2f" if step < 1 else "%.0f",
        )

calculate = st.button("Calculate / 计算", type="primary")

if calculate:
    try:
        model = load_model(mode)
        probability = predict_probability(model, values)
        percent = probability * 100
        label, color = risk_level(probability)

        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-title">您的心血管疾病风险值：</div>'
            f'<div class="risk-number" style="color:{color};">{percent:.2f}%</div>',
            unsafe_allow_html=True,
        )
        st.progress(probability)
        st.markdown(
            f"""
            <table class="risk-table">
                <thead>
                    <tr><th colspan="3">CVD Risk Prediction</th></tr>
                </thead>
                <tbody>
                    <tr>
                        <td class="risk-chip" style="background:{color};"></td>
                        <td>您的风险</td>
                        <td style="text-align:right;">{percent:.2f}%</td>
                    </tr>
                    <tr>
                        <td class="risk-chip" style="background:#10b981;"></td>
                        <td>风险等级</td>
                        <td style="text-align:right;">{label}</td>
                    </tr>
                    <tr>
                        <td class="risk-chip" style="background:#f59e0b;"></td>
                        <td>使用模型</td>
                        <td style="text-align:right;">{MODEL_CONFIG[mode]['model_name']}</td>
                    </tr>
                </tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    except Exception as exc:
        st.error(f"预测失败：{exc}")
else:
    st.info("请填写指标后点击 Calculate / 计算。")

st.markdown(
    '<div class="footer-note">说明：本页面用于统计建模比赛展示。预测结果由已训练模型输出，'
    '部署到 Streamlit Cloud 时请确保 models 目录随代码一同上传到 GitHub。</div>',
    unsafe_allow_html=True,
)
st.markdown("</div>", unsafe_allow_html=True)
