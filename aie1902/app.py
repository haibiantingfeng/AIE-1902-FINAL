import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="时间序列预测WebAPP", layout="wide")
st.title("时间序列预测 | 单步预测 + 回测评估")

def create_features(data, window=20):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i-window:i])
        y.append(data[i])
    return np.array(X), np.array(y)

def train_model(train_data, window=20):
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_data.reshape(-1, 1))
    
    X_train, y_train = create_features(train_scaled.flatten(), window)
    if len(X_train) < 1:
        return None, None
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    return model, scaler

def predict_one_step(model, scaler, data, window=20):
    data_scaled = scaler.transform(data.reshape(-1, 1)).flatten()
    X = data_scaled[-window:].reshape(1, -1)
    pred_scaled = model.predict(X)[0]
    pred = scaler.inverse_transform([[pred_scaled]])[0, 0]
    return pred

upload_file = st.file_uploader("上传Excel文件（.xlsx）", type="xlsx")

if upload_file:
    df = pd.read_excel(upload_file, sheet_name=0)
    
    st.subheader("原始数据预览")
    st.dataframe(df.head(10), use_container_width=True)
    
    if "y" not in df.columns:
        st.error("错误：Excel文件必须包含名为 'y' 的列！")
        st.stop()
    
    if df["y"].isna().any():
        st.error("错误：'y' 列包含缺失值！请检查数据。")
        st.stop()
    
    y = df["y"].values
    has_date = "date" in df.columns
    
    if has_date:
        date = pd.to_datetime(df["date"], errors="coerce")
        df = pd.DataFrame({"date": date, "y": y})
    else:
        df = pd.DataFrame({"y": y})
    
    N = len(y)
    st.info(f"数据总量：{N} 条")
    
    split_idx = int(N * 0.8)
    train_y = y[:split_idx]
    test_y = y[split_idx:]
    
    st.info(f"训练集（前80%）：{split_idx} 条 | 测试集（后20%）：{len(test_y)} 条")
    
    st.subheader("Part 1: 单步预测")
    st.info("使用全部数据预测下一个时间点 y_{N+1}...")
    
    model_full, scaler_full = train_model(y, window=20)
    
    if model_full is None:
        st.error("错误：数据量不足，无法训练模型！")
        st.stop()
    
    next_pred = predict_one_step(model_full, scaler_full, y, window=20)
    
    col1, col2 = st.columns(2)
    col1.metric("下一个时间点预测值", round(next_pred, 4))
    col2.metric("最后一个真实值", round(y[-1], 4))
    
    st.subheader("Part 2: 回测评估（滚动预测）")
    st.info("正在进行80%训练集 + 20%测试集的滚动预测...")
    
    window = 20
    test_predictions = []
    
    for i in range(len(test_y)):
        train_end_idx = split_idx + i
        train_data = y[:train_end_idx]
        
        if len(train_data) < window:
            test_predictions.append(np.nan)
            continue
        
        model, scaler = train_model(train_data, window)
        
        if model is None:
            test_predictions.append(np.nan)
            continue
            
        pred = predict_one_step(model, scaler, train_data, window)
        test_predictions.append(pred)
    
    test_predictions = np.array(test_predictions)
    
    valid_mask = ~np.isnan(test_predictions)
    test_y_valid = test_y[valid_mask]
    test_pred_valid = test_predictions[valid_mask]
    
    if len(test_y_valid) > 0:
        mae = mean_absolute_error(test_y_valid, test_pred_valid)
        mse = mean_squared_error(test_y_valid, test_pred_valid)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((test_y_valid - test_pred_valid) / test_y_valid)) * 100
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("MAE", round(mae, 4))
        col2.metric("RMSE", round(rmse, 4))
        col3.metric("MSE", round(mse, 4))
        col4.metric("MAPE (%)", round(mape, 4))
    
    st.subheader("测试集预测结果")
    if has_date:
        result_df = pd.DataFrame({
            "date": df["date"].iloc[split_idx:],
            "y": test_y,
            "forecast": test_predictions
        })
    else:
        result_df = pd.DataFrame({
            "y": test_y,
            "forecast": test_predictions
        })
    
    st.dataframe(result_df, use_container_width=True)
    
    fig = go.Figure()
    
    if has_date:
        fig.add_trace(go.Scatter(
            x=df["date"].iloc[:split_idx],
            y=train_y,
            name="训练集真实值",
            mode="lines",
            line=dict(color="#1f77b4", width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=df["date"].iloc[split_idx:],
            y=test_y,
            name="测试集真实值",
            mode="lines+markers",
            line=dict(color="#2ca02c", width=2),
            marker=dict(color="#2ca02c", size=6)
        ))
        
        fig.add_trace(go.Scatter(
            x=df["date"].iloc[split_idx:],
            y=test_predictions,
            name="测试集预测值",
            mode="lines+markers",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
            marker=dict(color="#ff7f0e", size=6)
        ))
    else:
        fig.add_trace(go.Scatter(
            x=list(range(split_idx)),
            y=train_y,
            name="训练集真实值",
            mode="lines",
            line=dict(color="#1f77b4", width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=list(range(split_idx, N)),
            y=test_y,
            name="测试集真实值",
            mode="lines+markers",
            line=dict(color="#2ca02c", width=2),
            marker=dict(color="#2ca02c", size=6)
        ))
        
        fig.add_trace(go.Scatter(
            x=list(range(split_idx, N)),
            y=test_predictions,
            name="测试集预测值",
            mode="lines+markers",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
            marker=dict(color="#ff7f0e", size=6)
        ))
    
    fig.update_layout(
        title="时间序列预测：训练集 + 测试集",
        xaxis_title="时间",
        yaxis_title="值",
        legend=dict(font=dict(size=12)),
        hovermode="x unified",
        width=1200,
        height=600
    )
    
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="lightgray")
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="lightgray")
    
    st.plotly_chart(fig, use_container_width=True)
    
    output_df = pd.DataFrame({"y": test_predictions})
    if has_date:
        output_df["date"] = df["date"].iloc[split_idx:].values
        output_df = output_df[["date", "y"]]
    
    excel_buffer = pd.ExcelWriter("forecast_results.xlsx", engine="openpyxl")
    output_df.to_excel(excel_buffer, index=False)
    excel_buffer.close()
    
    with open("forecast_results.xlsx", "rb") as f:
        excel_data = f.read()
    
    st.download_button(
        label="下载预测结果Excel文件",
        data=excel_data,
        file_name="forecast_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )