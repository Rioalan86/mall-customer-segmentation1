
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Mall Insight | Customer Analytics",
    page_icon="🛍️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #111D32;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .main-title {
        font-size: 32px;
        font-weight: 800;
        color: #172B4D;
    }

    .sub-title {
        color: #64748B;
        font-size: 15px;
    }

    div[data-testid="stMetric"] {
        background: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #E5EAF2;
    }

    .info-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #E5EAF2;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD MODEL DAN SCALER
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_model()
except Exception as e:
    st.error(f"Gagal memuat model atau scaler: {e}")
    st.stop()

# ==========================================
# 3. LOAD DATASET
# ==========================================

@st.cache_data
def load_dataset(file):
    return pd.read_csv(file)

st.sidebar.title("🛍️ MALL INSIGHT")
st.sidebar.caption("Customer Segmentation System")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "Upload Mall Customers CSV",
    type=["csv"]
)

df = None

if uploaded_file is not None:
    try:
        df = load_dataset(uploaded_file)
    except Exception as e:
        st.sidebar.error(f"Gagal membaca CSV: {e}")

elif os.path.exists("Mall_Customers.csv"):
    try:
        df = load_dataset("Mall_Customers.csv")
    except Exception as e:
        st.sidebar.error(f"Gagal membaca dataset: {e}")

# ==========================================
# 4. PROSES DATA DAN CLUSTER
# ==========================================

required_columns = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

if df is not None:

    if not all(col in df.columns for col in required_columns):
        st.error("Kolom Annual Income atau Spending Score tidak ditemukan.")
        st.stop()

    if df[required_columns].isnull().any().any():
        st.error("Dataset memiliki nilai kosong pada fitur clustering.")
        st.stop()

    X = df[required_columns]

    X_scaled = scaler.transform(X)

    df["Cluster"] = model.predict(X_scaled)

    profiles = df.groupby("Cluster").agg(
        Jumlah_Pelanggan=("Cluster", "count"),
        Rata_Rata_Usia=("Age", "mean"),
        Rata_Rata_Pendapatan=("Annual Income (k$)", "mean"),
        Rata_Rata_Spending=("Spending Score (1-100)", "mean")
    ).round(2)

    income_median = df["Annual Income (k$)"].median()
    spending_median = df["Spending Score (1-100)"].median()

# ==========================================
# 5. MENU NAVIGASI
# ==========================================

menu = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Customer Prediction",
        "Cluster Analysis",
        "Model Evaluation"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Machine Learning Project")
st.sidebar.caption("Algorithm: K-Means Clustering")

# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Mall Customer Analytics</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Customer Segmentation Dashboard using K-Means Clustering</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# ==========================================
# 7. OVERVIEW
# ==========================================

if menu == "Overview":

    st.subheader("Dashboard Overview")

    if df is None:
        st.warning(
            "Dataset belum tersedia. Upload Mall_Customers.csv "
            "melalui sidebar untuk melihat dashboard lengkap."
        )
        st.stop()

    total_customers = len(df)
    total_clusters = df["Cluster"].nunique()
    avg_income = df["Annual Income (k$)"].mean()
    avg_spending = df["Spending Score (1-100)"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", total_customers)
    col2.metric("Total Clusters", total_clusters)
    col3.metric("Average Income", f"{avg_income:.1f} k$")
    col4.metric("Average Spending", f"{avg_spending:.1f}")

    st.markdown("### Customer Distribution")

    cluster_counts = (
        df["Cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_counts.columns = ["Cluster", "Jumlah"]

    fig = px.bar(
        cluster_counts,
        x="Cluster",
        y="Jumlah",
        color="Cluster",
        text="Jumlah",
        title="Jumlah Pelanggan pada Setiap Cluster",
        template="plotly_white"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Cluster",
        yaxis_title="Jumlah Pelanggan"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("### Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Jumlah baris:**", df.shape[0])

    with col2:
        st.write("**Jumlah kolom:**", df.shape[1])

# ==========================================
# 8. CUSTOMER PREDICTION
# ==========================================

elif menu == "Customer Prediction":

    st.subheader("Customer Segmentation Prediction")

    st.write(
        "Masukkan informasi pelanggan untuk mengetahui "
        "kelompok pelanggan berdasarkan model K-Means."
    )

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(
            "Annual Income (k$)",
            min_value=0.0,
            max_value=1000.0,
            value=60.0,
            step=1.0
        )

    with col2:
        spending = st.slider(
            "Spending Score (1-100)",
            min_value=1,
            max_value=100,
            value=50
        )

    if st.button(
        "Prediksi Segmentasi",
        type="primary",
        use_container_width=True
    ):

        input_data = np.array([[income, spending]])

        input_scaled = scaler.transform(input_data)

        cluster = int(model.predict(input_scaled)[0])

        st.success("Prediksi berhasil!")

        st.markdown("### Prediction Result")

        col1, col2, col3 = st.columns(3)

        col1.metric("Cluster Pelanggan", f"Cluster {cluster}")
        col2.metric("Annual Income", f"{income} k$")
        col3.metric("Spending Score", spending)

        if df is not None:

            profile = profiles.loc[cluster]

            avg_cluster_income = profile["Rata_Rata_Pendapatan"]
            avg_cluster_spending = profile["Rata_Rata_Spending"]

            if (
                avg_cluster_income >= income_median
                and avg_cluster_spending >= spending_median
            ):
                category = "High Income - High Spending"
                recommendation = (
                    "Berikan layanan premium, reward, "
                    "dan program loyalitas."
                )

            elif (
                avg_cluster_income >= income_median
                and avg_cluster_spending < spending_median
            ):
                category = "High Income - Low Spending"
                recommendation = (
                    "Berikan penawaran eksklusif dan "
                    "promosi produk premium."
                )

            elif (
                avg_cluster_income < income_median
                and avg_cluster_spending >= spending_median
            ):
                category = "Low Income - High Spending"
                recommendation = (
                    "Berikan diskon, voucher, dan program bundling."
                )

            else:
                category = "Low Income - Low Spending"
                recommendation = (
                    "Berikan promosi ekonomis dan penawaran menarik."
                )

            st.markdown("### Customer Profile")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Average Income",
                f"{avg_cluster_income:.2f} k$"
            )

            col2.metric(
                "Average Spending",
                f"{avg_cluster_spending:.2f}"
            )

            col3.metric(
                "Customers in Cluster",
                int(profile["Jumlah_Pelanggan"])
            )

            st.info(f"**Kategori Cluster:** {category}")

            st.markdown("### Marketing Recommendation")
            st.write(recommendation)

        else:
            st.info(
                "Upload dataset untuk melihat profil dan "
                "rekomendasi pemasaran cluster."
            )

# ==========================================
# 9. CLUSTER ANALYSIS
# ==========================================

elif menu == "Cluster Analysis":

    st.subheader("Cluster Analysis")

    if df is None:
        st.warning("Upload Mall_Customers.csv terlebih dahulu.")
        st.stop()

    st.write(
        "Visualisasi pengelompokan pelanggan berdasarkan "
        "Annual Income dan Spending Score."
    )

    fig = px.scatter(
        df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color=df["Cluster"].astype(str),
        hover_data=["CustomerID", "Age", "Gender"],
        title="Customer Segmentation Visualization",
        labels={"color": "Cluster"},
        template="plotly_white"
    )

    # Menampilkan centroid
    centroids_original = scaler.inverse_transform(
        model.cluster_centers_
    )

    fig.add_trace(
        go.Scatter(
            x=centroids_original[:, 0],
            y=centroids_original[:, 1],
            mode="markers",
            name="Centroids",
            marker=dict(
                symbol="x",
                size=16,
                color="black",
                line=dict(width=3)
            )
        )
    )

    fig.update_layout(
        height=550,
        xaxis_title="Annual Income (k$)",
        yaxis_title="Spending Score (1-100)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Cluster Profile")

    st.dataframe(
        profiles,
        use_container_width=True
    )

    st.markdown("### Cluster Comparison")

    profile_chart = profiles[
        [
            "Rata_Rata_Pendapatan",
            "Rata_Rata_Spending"
        ]
    ].reset_index()

    fig2 = px.bar(
        profile_chart,
        x="Cluster",
        y=[
            "Rata_Rata_Pendapatan",
            "Rata_Rata_Spending"
        ],
        barmode="group",
        title="Perbandingan Rata-Rata Setiap Cluster",
        template="plotly_white"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Cluster Details")

    selected_cluster = st.selectbox(
        "Pilih Cluster",
        sorted(df["Cluster"].unique())
    )

    selected_data = df[
        df["Cluster"] == selected_cluster
    ]

    st.write(
        f"Jumlah pelanggan pada Cluster {selected_cluster}: "
        f"{len(selected_data)}"
    )

    st.dataframe(
        selected_data,
        use_container_width=True
    )

# ==========================================
# 10. MODEL EVALUATION
# ==========================================

elif menu == "Model Evaluation":

    st.subheader("Model Performance Evaluation")

    st.write(
        "Evaluasi kualitas dan kestabilan hasil "
        "pengelompokan menggunakan metrik clustering."
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Silhouette Score",
        "0.5547",
        help="Semakin mendekati 1, pemisahan cluster semakin baik."
    )

    col2.metric(
        "Davies-Bouldin Index",
        "0.5722",
        help="Semakin rendah, semakin baik."
    )

    col3, col4 = st.columns(2)

    col3.metric(
        "Calinski-Harabasz Index",
        "248.6493"
    )

    col4.metric(
        "Average ARI",
        "1.0000",
        help="Konsistensi hasil pada pengujian random state."
    )

    st.markdown("### Evaluation Interpretation")

    st.info(
        "Silhouette Score 0.5547 menunjukkan pemisahan "
        "cluster yang cukup baik."
    )

    st.info(
        "Davies-Bouldin Index 0.5722 menunjukkan "
        "kekompakan dan pemisahan cluster yang cukup baik."
    )

    st.info(
        "ARI 1.0000 menunjukkan hasil pengelompokan "
        "konsisten pada pengujian random state yang dilakukan."
    )

    st.warning(
        "Accuracy, Precision, Recall, F1-score, dan "
        "Confusion Matrix tidak digunakan secara langsung "
        "karena proyek ini menggunakan Unsupervised Learning "
        "tanpa label kelas aktual."
    )

    st.markdown("### Model Information")

    st.write("**Algorithm:** K-Means Clustering")
    st.write("**Data Features:** Annual Income dan Spending Score")
    st.write("**Preprocessing:** StandardScaler")
    st.write("**Model:** kmeans_model.pkl")
    st.write("**Scaler:** scaler.pkl")

# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    "<center style='color:gray;'>"
    "Mall Insight | Customer Segmentation "
    "using K-Means Clustering"
    "</center>",
    unsafe_allow_html=True
)