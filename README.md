# 心血管疾病风险预测 Streamlit 应用

这是统计建模比赛使用的心血管疾病风险预测网页。应用包含女性模式和男性模式：

- 女性模式：加载 `models/xgboost_model(3).pkl`
- 男性模式：加载 `models/logistic_model(3).pkl`
- 两种模式均输入 8 个指标：`DM_AGE`、`PM_SBP`、`PM_DBP`、`PM_BMI`、`PM_WC`、`MH_NBMED`、`DM_TDI`、`LS_SMK`

## 本地运行

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 部署到 Streamlit Cloud

1. 将本目录中的所有文件上传到 GitHub 仓库。
2. 确认仓库结构如下：

```text
.
├── streamlit_app.py
├── requirements.txt
└── models
    ├── xgboost_model(3).pkl
    └── logistic_model(3).pkl
```

3. 使用 GitHub 账号登录 Streamlit Cloud。
4. 新建应用，选择该仓库，主文件填写 `streamlit_app.py`。
5. 部署成功后即可获得公网访问网址，评委可直接打开该网址访问。

## 指标编码提醒

请确保 `MH_NBMED`、`DM_TDI`、`LS_SMK` 的输入编码方式与训练模型时保持一致。网页会按如下顺序送入模型：

```text
DM_AGE, PM_SBP, PM_DBP, PM_BMI, PM_WC, MH_NBMED, DM_TDI, LS_SMK
```
