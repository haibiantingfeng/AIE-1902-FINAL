import streamlit as st
import pandas as pd
import numpy as np

st.title("测试应用")
st.write("环境检查通过！")

upload_file = st.file_uploader("上传Excel文件", type="xlsx")
if upload_file:
    df = pd.read_excel(upload_file)
    st.dataframe(df.head())