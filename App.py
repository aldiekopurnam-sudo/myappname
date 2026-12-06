import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Local Climate Analyzer",
    page_icon="🌦️",
    layout="wide"
)

st.title("🌦️ LOCAL CLIMATE ANALYZER")
st.subheader("Analisis Pola Perubahan Cuaca dan Iklim Lokal")
st.write("Analisis suhu dan curah hujan menggunakan K-Means Clustering.")

st.sidebar.header("Pengaturan Analisis")
k = st.sidebar.slider("Jumlah Cluster", 2, 5, 3)

file = st.file_uploader(
    "Upload data cuaca (CSV)",
    type=["csv"]
)

if file:
    df = pd.read_csv(file)

    st.subheader("Data Cuaca")
    st.dataframe(df)

    fitur = df[["Suhu", "Curah_Hujan"]].dropna()

    scaler = StandardScaler()
    X = scaler.fit_transform(fitur)

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    df = df.loc[fitur.index].copy()
    df["Cluster"] = model.fit_predict(X)

    st.subheader("Visualisasi Clustering")

    fig, ax = plt.subplots()
    ax.scatter(
        df["Suhu"],
        df["Curah_Hujan"],
        c=df["Cluster"],
        cmap="viridis",
        s=100
    )

    ax.set_xlabel("Suhu (°C)")
    ax.set_ylabel("Curah Hujan (mm)")
    st.pyplot(fig)

    st.subheader("Rata-rata Setiap Cluster")
    st.dataframe(
        df.groupby("Cluster")[["Suhu", "Curah_Hujan"]].mean()
    )

    st.subheader("Hasil Pengelompokan")
    st.dataframe(df)

else:
    st.info("Silakan upload dataset cuaca dalam format CSV.")
