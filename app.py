from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

# =========================================================
# KONFIGURASI APLIKASI
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Model_BPNN_Terbaik.pkl"
DATA_PATH = BASE_DIR / "Concrete_Data.xls"
COMPARISON_PATH = BASE_DIR / "Perbandingan_3_Model_BPNN.xlsx"
PREDICTION_PATH = BASE_DIR / "Hasil_Prediksi_Model_Terbaik.xlsx"

st.set_page_config(
    page_title="Prediksi Kuat Tekan Beton | BPNN",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# TAMPILAN / CSS
# =========================================================
st.markdown("""
<style>

/* =================================
   FONT DAN WARNA DASAR
================================= */

html, body, [class*="css"], .stApp {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F5F7FB;
    color: #172B49 !important;
}

/* WARNA TEKS UTAMA */
.stApp {
    background-color: #F5F7FB;
    color: #172B49;
}

.stApp p,
.stApp li,
.stApp label,
.stApp small,
.stApp strong {
    color: #172B49 !important;
}

/* TEKS MARKDOWN */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stCaptionContainer"] {
    color: #172B49 !important;
}

/* Heading */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5 {
    color: #142D4E !important;
    font-weight: 800;
}

/* =================================
   SIDEBAR
================================= */
/* TEKS SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #101D35;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {
    color: #FFFFFF !important;
}

/* =================================
   INPUT DAN SELECTBOX
================================= */

.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stTextArea textarea {
    color: #172B49 !important;
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
}

.stNumberInput label,
.stTextInput label,
.stSelectbox label {
    color: #172B49 !important;
    font-weight: 600;
}

/* =================================
   TOMBOL
================================= */

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #245B91 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 700;
    min-height: 44px;
}

div.stButton > button p,
div.stFormSubmitButton > button p {
    color: #FFFFFF !important;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #174574 !important;
    color: #FFFFFF !important;
}

/* =================================
   CARD
================================= */

.info-card {
    background-color: #FFFFFF;
    border: 1px solid #E7ECF3;
    border-radius: 16px;
    padding: 19px 20px;
    min-height: 125px;
    box-shadow: 0 4px 14px rgba(25,45,75,.035);
}

.info-card .label {
    color: #52647D !important;
    font-size: 12px;
    font-weight: 700;
}

.info-card .value {
    color: #142D4E !important;
    font-size: 25px;
    font-weight: 800;
}

.info-card .note {
    color: #64748B !important;
    font-size: 11px;
}

/* =================================
   PANEL
================================= */

.soft-panel {
    background-color: #FFFFFF;
    border: 1px solid #E7ECF3;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 4px 14px rgba(25,45,75,.035);
}

.soft-panel p,
.soft-panel li,
.soft-panel h3,
.soft-panel h4 {
    color: #172B49 !important;
}

/* =================================
   HERO
================================= */

.hero {
    background: linear-gradient(
        120deg,
        #132746 0%,
        #244D7D 58%,
        #3976A8 100%
    );
    padding: 34px 38px;
    border-radius: 22px;
    color: #FFFFFF !important;
    margin: 8px 0 24px 0;
}

.hero h1 {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: clamp(25px, 3vw, 36px);
    line-height: 1.2;
    font-weight: 800;
}

.hero p {
    color: #E0EAFA !important;
    font-size: 15px;
    line-height: 1.7;
}

.hero .eyebrow {
    color: #A9CFFF !important;
}

.hero h1,
.hero h1 span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* =================================
   HASIL PREDIKSI
================================= */

.result-panel {
    background: linear-gradient(135deg, #EAF3FF, #F5F9FF);
    border: 1px solid #D5E5FA;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}

.result-label {
    color: #526B8A !important;
    font-size: 13px;
    font-weight: 700;
}

.result-value {
    color: #164B83 !important;
    font-size: 42px;
    font-weight: 800;
}

.result-unit {
    color: #526B8A !important;
}

/* =================================
   METRIC
================================= */

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E7ECF3;
    border-radius: 14px;
    padding: 15px 17px;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #172B49 !important;
}

/* =================================
   TABEL DAN DATAFRAME
================================= */

[data-testid="stDataFrame"] {
    color: #172B49 !important;
}

[data-testid="stDataFrame"] * {
    color: #172B49 !important;
}

/* =================================
   TAB DAN EXPANDER
================================= */

button[data-baseweb="tab"] {
    color: #172B49 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #245B91 !important;
    font-weight: 700;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #172B49 !important;
}

/* =================================
   JUDUL DAN KETERANGAN
================================= */

.eyebrow {
    color: #245B91 !important;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 11px;
    font-weight: 800;
}

.section-title {
    color: #142D4E !important;
    font-size: 21px;
    font-weight: 800;
}

.section-subtitle {
    color: #52647D !important;
    font-size: 13px;
}

.small-muted {
    color: #64748B !important;
    font-size: 12px;
}

.step-number {
    background: #E8F1FC;
    color: #245B91 !important;
    border-radius: 9px;
    padding: 5px 9px;
    font-weight: 800;
}

/* =================================
   KOTAK NOTIFIKASI KUSTOM
================================= */

.alert-box {
    border-radius: 12px;
    padding: 14px 18px;
    margin: 10px 0;
    font-size: 14px;
    line-height: 1.6;
    border: 1px solid;
}

.alert-info    { background: #E8F1FC; border-color: #B9D4F5; }
.alert-success { background: #E7F6EC; border-color: #A7DDB7; }
.alert-warning { background: #FEF6DD; border-color: #F3DB8B; }
.alert-error   { background: #FDECEC; border-color: #F5B5B5; }

.alert-info,    .alert-info *    { color: #1E3A8A !important; }
.alert-success, .alert-success * { color: #14532D !important; }
.alert-warning, .alert-warning * { color: #713F12 !important; }
.alert-error,   .alert-error *   { color: #7F1D1D !important; }

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# MEMUAT MODEL DAN DATA PENDUKUNG
# =========================================================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None
    return pd.read_excel(DATA_PATH)


@st.cache_data
def load_comparison():
    if not COMPARISON_PATH.exists():
        return None
    return pd.read_excel(COMPARISON_PATH)


@st.cache_data
def load_prediction_results():
    if not PREDICTION_PATH.exists():
        return None
    return pd.read_excel(PREDICTION_PATH)


paket = load_model()


def card(label, value, note=""):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_header(kicker, title, description):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-subtitle">{description}</div>', unsafe_allow_html=True)


def alert(kind, text):
    """Kotak notifikasi kustom. kind: info | success | warning | error"""
    st.markdown(
        f'<div class="alert-box alert-{kind}">{text}</div>',
        unsafe_allow_html=True
    )


# =========================================================
# SIDEBAR NAVIGASI
# =========================================================
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="brand-icon">🏗️</div>
        <h2>ConcreteStrength AI</h2>
        <p>Prediksi kuat tekan beton berbasis BPNN</p>
    </div>
    """, unsafe_allow_html=True)

    menu = st.radio(
        "MENU UTAMA",
        ["Beranda", "Prediksi", "Tentang Model"],
        label_visibility="visible"
    )

    st.markdown("---")
    st.caption("IMPLEMENTASI PENELITIAN")
    st.markdown("**Backpropagation Neural Network**")
    st.markdown(
        '<p style="color:#aab8d0;font-size:11px;">Prediksi kuat tekan beton berdasarkan komposisi material penyusunnya.</p>',
        unsafe_allow_html=True
    )


if paket is None:
    alert(
        "error",
        "File Model_BPNN_Terbaik.pkl belum ditemukan. "
        "Letakkan file tersebut dalam folder yang sama dengan app.py."
    )
    st.stop()

model = paket["model"]
scaler_X = paket["scaler_X"]
scaler_y = paket["scaler_y"]
fitur = paket["fitur"]
nama_model = paket.get("nama_model", "Model BPNN Terbaik")
batas_iqr = paket.get("batas_iqr", {})
cap_outliers = paket.get("cap_outliers", False)


# =========================================================
# HALAMAN BERANDA
# =========================================================
if menu == "Beranda":
    st.markdown("""
    <div class="hero">
        <div class="eyebrow" style="color:#a9cfff;">APLIKASI PREDIKSI BERBASIS JARINGAN SARAF TIRUAN</div>
        <h1>Prediksi Kuat Tekan Beton<br>Berdasarkan Komposisi Material</h1>
        <p>
            Aplikasi ini menerapkan metode Backpropagation Neural Network (BPNN)
            untuk memperkirakan kuat tekan beton berdasarkan komposisi material
            penyusunnya dan umur beton.
        </p>
    </div>
    """, unsafe_allow_html=True)

    show_header(
        "RINGKASAN APLIKASI",
        "Prediksi berbasis model BPNN",
        "Masukkan komposisi material pada halaman Prediksi untuk memperoleh estimasi kuat tekan beton."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        card("METODE", "BPNN", "Backpropagation Neural Network")
    with c2:
        card("JUMLAH FITUR", str(len(fitur)), "Variabel masukan komposisi dan umur beton")
    with c3:
        card("MODEL AKTIF", nama_model.replace("Model ", ""), "Model terpilih dari eksperimen")

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
        st.markdown("### Cara menggunakan aplikasi")
        st.markdown("""
        1. Buka halaman **Prediksi** melalui menu di sebelah kiri.
        2. Masukkan nilai setiap material beton sesuai satuan yang diminta.
        3. Masukkan umur beton dalam satuan hari.
        4. Tekan tombol **Hitung Prediksi**.
        5. Hasil estimasi kuat tekan beton akan ditampilkan dalam MPa.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
        st.markdown("### Variabel masukan")
        st.markdown("""
        - Semen (*Cement*)
        - *Blast Furnace Slag*
        - *Fly Ash*
        - Air (*Water*)
        - *Superplasticizer*
        - Agregat kasar (*Coarse Aggregate*)
        - Agregat halus (*Fine Aggregate*)
        - Umur beton (*Age*)
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    alert(
        "info",
        "Hasil yang ditampilkan merupakan estimasi dari model pembelajaran mesin, "
        "bukan pengganti pengujian kuat tekan beton di laboratorium."
    )


# =========================================================
# HALAMAN PREDIKSI
# =========================================================
elif menu == "Prediksi":
    show_header(
        "PREDIKSI KUAT TEKAN",
        "Masukkan komposisi material beton",
        "Seluruh komposisi material menggunakan satuan kg/m³, sedangkan umur beton menggunakan hari."
    )

    nama_fitur = {
        "Cement": "Semen",
        "Blast Furnace Slag": "Blast Furnace Slag",
        "Fly Ash": "Fly Ash",
        "Water": "Air",
        "Superplasticizer": "Superplasticizer",
        "Coarse Aggregate": "Agregat Kasar",
        "Fine Aggregate": "Agregat Halus",
        "Age": "Umur Beton"
    }

    nilai_awal = {
        "Cement": 300.0,
        "Blast Furnace Slag": 0.0,
        "Fly Ash": 0.0,
        "Water": 180.0,
        "Superplasticizer": 0.0,
        "Coarse Aggregate": 1000.0,
        "Fine Aggregate": 800.0,
        "Age": 28.0
    }

    input_data = {}
    with st.form("form_prediksi"):
        st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
        st.markdown("#### Komposisi material")
        st.caption("Isi nilai berdasarkan kebutuhan campuran beton yang ingin diprediksi.")

        kolom_kiri, kolom_kanan = st.columns(2)
        for i, kolom in enumerate(fitur):
            label = next(
                (v for k, v in nama_fitur.items() if kolom.startswith(k)),
                kolom
            )
            unit = "hari" if kolom.startswith("Age") else "kg/m³"
            default = next(
                (v for k, v in nilai_awal.items() if kolom.startswith(k)),
                0.0
            )
            target_col = kolom_kiri if i % 2 == 0 else kolom_kanan

            with target_col:
                input_data[kolom] = st.number_input(
                    f"{label} ({unit})",
                    min_value=0.0,
                    value=float(default),
                    step=1.0,
                    key=f"input_{i}"
                )

        submitted = st.form_submit_button(
            "Hitung Prediksi",
            use_container_width=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        if input_data.get(next((f for f in fitur if f.startswith("Cement")), ""), 0) <= 0:
            alert("warning", "Nilai semen harus lebih besar dari 0.")
        elif input_data.get(next((f for f in fitur if f.startswith("Age")), ""), 0) <= 0:
            alert("warning", "Umur beton harus lebih besar dari 0 hari.")
        else:
            data_input = pd.DataFrame([input_data], columns=fitur)
            data_proses = data_input.copy()

            # Terapkan batas IQR yang sama dengan proses pelatihan.
            if cap_outliers and batas_iqr:
                for kolom, nilai_batas in batas_iqr.items():
                    if kolom in data_proses.columns:
                        bawah, atas = nilai_batas
                        data_proses[kolom] = data_proses[kolom].clip(
                            lower=bawah,
                            upper=atas
                        )

            # Scaling fitur, prediksi, lalu kembalikan target ke MPa.
            data_scaled = scaler_X.transform(data_proses)
            hasil_scaled = model.predict(data_scaled)
            hasil_prediksi = scaler_y.inverse_transform(
                np.asarray(hasil_scaled).reshape(-1, 1)
            )[0, 0]

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="eyebrow">HASIL PERHITUNGAN MODEL</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="result-panel">
                    <div class="result-label">Estimasi kuat tekan beton</div>
                    <div class="result-value">{hasil_prediksi:.2f}</div>
                    <div class="result-unit">Megapascal (MPa)</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("Lihat ringkasan data masukan dan prapemrosesan"):
                ringkasan = pd.DataFrame({
                    "Variabel": fitur,
                    "Nilai Masukan": data_input.iloc[0].values,
                    "Nilai Setelah IQR Capping": data_proses.iloc[0].values
                })
                st.dataframe(ringkasan, use_container_width=True, hide_index=True)

            st.caption(
                f"Model yang digunakan: {nama_model}. "
                "Nilai prediksi merupakan estimasi dan perlu diverifikasi melalui pengujian laboratorium."
            )


# =========================================================
# HALAMAN TENTANG MODEL
# =========================================================
elif menu == "Tentang Model":
    show_header(
        "INFORMASI PENELITIAN",
        "Tentang model BPNN",
        "Ringkasan dataset, tahapan prapemrosesan, eksperimen arsitektur, dan evaluasi model."
    )

    # Dataset dan ringkasan cleaning
    df = load_dataset()
    comparison = load_comparison()
    prediction_results = load_prediction_results()

    st.markdown("### 1. Dataset dan pemeriksaan awal")
    if df is not None:
        jumlah_awal = len(df)
        missing_total = int(df.isnull().sum().sum())
        duplikat = int(df.duplicated().sum())
        df_bersih = df.drop_duplicates().copy()
        kategorikal = df_bersih.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        a, b, c, d = st.columns(4)
        with a:
            card("JUMLAH DATA AWAL", f"{jumlah_awal:,}", "Baris pada dataset")
        with b:
            card("MISSING VALUE", f"{missing_total:,}", "Total seluruh kolom")
        with c:
            card("DATA DUPLIKAT", f"{duplikat:,}", "Baris identik sebelum dihapus")
        with d:
            card("DATA SETELAH CLEANING", f"{len(df_bersih):,}", "Setelah penghapusan duplikat")

        st.markdown("<br>", unsafe_allow_html=True)
        tab1, tab2 = st.tabs(["Pemeriksaan missing value", "Pemeriksaan tipe data"])
        with tab1:
            missing_table = pd.DataFrame({
                "Nama Kolom": df.columns,
                "Jumlah Missing Value": df.isnull().sum().values,
                "Persentase (%)": (df.isnull().sum().values / len(df) * 100).round(2)
            })
            st.dataframe(missing_table, use_container_width=True, hide_index=True)
            if missing_total == 0:
                alert("success", "Dataset tidak memiliki missing value sehingga tidak diperlukan imputasi.")
            else:
                alert("warning", "Dataset memiliki missing value. Periksa kembali penanganannya sebelum pelatihan.")
        with tab2:
            tipe_table = pd.DataFrame({
                "Nama Kolom": df_bersih.columns,
                "Tipe Data": df_bersih.dtypes.astype(str).values
            })
            st.dataframe(tipe_table, use_container_width=True, hide_index=True)
            if len(kategorikal) == 0:
                alert("info", "Seluruh variabel bersifat numerik. Encoding tidak diperlukan.")
            else:
                alert("info", "Kolom kategorikal terdeteksi: " + ", ".join(kategorikal))
    else:
        alert(
            "warning",
            "File Concrete_Data.xls tidak ditemukan. Letakkan dataset di folder yang sama "
            "dengan app.py untuk menampilkan statistik pemeriksaan data."
        )

    st.markdown("---")
    st.markdown("### 2. Pembagian dataset")
    if df is not None:
        n_data = len(df.drop_duplicates())
        n_train = int(round(n_data * 0.70))
        n_temp = n_data - n_train
        n_val = n_temp - int(round(n_temp * 0.50))
        n_test = n_temp - n_val

        s1, s2, s3 = st.columns(3)
        with s1:
            card("TRAINING", f"{n_train:,}", "70% — pelatihan model")
        with s2:
            card("VALIDATION", f"{n_val:,}", "15% — pemilihan model")
        with s3:
            card("TESTING", f"{n_test:,}", "15% — evaluasi akhir")
        st.caption("Pembagian dilakukan menggunakan train_test_split dengan random_state=42.")
    else:
        st.write("Dataset dibagi menjadi 70% data training, 15% validation, dan 15% testing.")

    st.markdown("---")
    st.markdown("### 3. Deteksi dan penanganan outlier")
    st.write(
        "Deteksi outlier dilakukan pada data training menggunakan metode Interquartile Range (IQR). "
        "Boxplot digunakan untuk melihat sebaran data dan mengidentifikasi nilai yang berada di luar whisker. "
        "Penanganan dilakukan dengan IQR capping pada fitur yang dipilih; nilai target dan fitur Age tidak dicapping."
    )

    if df is not None:
        # Reproduksi pembagian training agar jumlah outlier konsisten dengan kode pelatihan.
        df_clean = df.drop_duplicates().copy()
        target_col = df_clean.columns[-1]
        X_all = df_clean.drop(columns=[target_col])
        X_train, _ = train_test_split(
            X_all,
            test_size=0.30,
            random_state=42
        )
        rows = []
        for col in X_train.columns:
            q1 = X_train[col].quantile(0.25)
            q3 = X_train[col].quantile(0.75)
            iqr = q3 - q1
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            count = int(((X_train[col] < low) | (X_train[col] > high)).sum())
            rows.append({
                "Fitur": col,
                "Batas Bawah": low,
                "Batas Atas": high,
                "Jumlah Kandidat Outlier": count
            })
        outlier_table = pd.DataFrame(rows)
        st.dataframe(
            outlier_table.style.format({
                "Batas Bawah": "{:.2f}",
                "Batas Atas": "{:.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )

    if cap_outliers:
        alert(
            "success",
            "IQR capping aktif pada aplikasi. Batas yang tersimpan dari data training "
            "diterapkan kembali pada data masukan sebelum scaling."
        )
        if batas_iqr:
            cap_table = pd.DataFrame([
                {"Fitur": k, "Batas Bawah": v[0], "Batas Atas": v[1]}
                for k, v in batas_iqr.items()
            ])
            st.dataframe(
                cap_table.style.format({
                    "Batas Bawah": "{:.2f}",
                    "Batas Atas": "{:.2f}"
                }),
                use_container_width=True,
                hide_index=True
            )
    else:
        alert("info", "IQR capping tidak diaktifkan pada model yang tersimpan.")

    st.markdown("---")
    st.markdown("### 4. Feature scaling")
    st.write(
        "StandardScaler digunakan untuk melakukan penskalaan fitur masukan (X) dan target (y). "
        "Scaler dilatih menggunakan data training saja, kemudian digunakan untuk mentransformasikan "
        "data validation dan testing. Pada aplikasi, scaler yang sama digunakan untuk memproses masukan "
        "pengguna dan hasil prediksi dikembalikan ke satuan MPa."
    )

    st.markdown("---")
    st.markdown("### 5. Eksperimen dan pemilihan arsitektur BPNN")
    st.write(
        "Tiga arsitektur hidden layer dibandingkan. Model terbaik dipilih berdasarkan nilai RMSE "
        "validation terkecil."
    )

    if comparison is not None:
        st.dataframe(
            comparison.style.format({
                col: "{:.4f}" for col in ["MAE", "MSE", "RMSE", "R2 Score"]
                if col in comparison.columns
            }),
            use_container_width=True,
            hide_index=True
        )
        if "RMSE" in comparison.columns and "Model" in comparison.columns:
            best_row = comparison.loc[comparison["RMSE"].idxmin()]
            alert(
                "success",
                f"Model dengan RMSE validation terkecil: <b>{best_row['Model']}</b> "
                f"(RMSE = {best_row['RMSE']:.4f})."
            )
    else:
        alert(
            "warning",
            "File Perbandingan_3_Model_BPNN.xlsx tidak ditemukan. "
            "Letakkan file hasil perbandingan model di folder yang sama dengan app.py."
        )

    st.markdown("#### Konfigurasi pelatihan")
    config1, config2, config3 = st.columns(3)
    with config1:
        card("FUNGSI AKTIVASI", "ReLU", "Hidden layer")
    with config2:
        card("OPTIMIZER", "Adam", "Solver pelatihan")
    with config3:
        card("LEARNING RATE", "0.001", "Learning rate awal")

    st.markdown("---")
    st.markdown("### 6. Evaluasi akhir pada data testing")
    if prediction_results is not None and {
        "Aktual (MPa)", "Prediksi (MPa)"
    }.issubset(prediction_results.columns):
        actual = prediction_results["Aktual (MPa)"].to_numpy()
        predicted = prediction_results["Prediksi (MPa)"].to_numpy()
        errors = np.abs(actual - predicted)
        mae_test = float(np.mean(errors))
        mse_test = float(np.mean((actual - predicted) ** 2))
        rmse_test = float(np.sqrt(mse_test))
        ss_res = float(np.sum((actual - predicted) ** 2))
        ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
        r2_test = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

        e1, e2, e3, e4 = st.columns(4)
        with e1:
            card("MAE", f"{mae_test:.4f}", "MPa")
        with e2:
            card("MSE", f"{mse_test:.4f}", "MPa²")
        with e3:
            card("RMSE", f"{rmse_test:.4f}", "MPa")
        with e4:
            card("R² SCORE", f"{r2_test:.4f}", "Koefisien determinasi")

        with st.expander("Lihat perbandingan nilai aktual dan prediksi"):
            st.dataframe(prediction_results, use_container_width=True, hide_index=True)
    else:
        alert(
            "warning",
            "File Hasil_Prediksi_Model_Terbaik.xlsx tidak ditemukan atau kolomnya tidak sesuai. "
            "File ini diperlukan untuk menampilkan evaluasi akhir model pada data testing."
        )

    st.markdown("---")
    st.markdown("### 7. Informasi model yang digunakan")
    st.markdown(f"""
    <div class="soft-panel">
        <b>Nama model:</b> {nama_model}<br>
        <b>Arsitektur hidden layer:</b> {model.hidden_layer_sizes}<br>
        <b>Jumlah fitur masukan:</b> {len(fitur)}<br>
        <b>Metode scaling:</b> StandardScaler<br>
        <b>Metode deteksi outlier:</b> Interquartile Range (IQR)<br>
        <b>Output:</b> Prediksi kuat tekan beton (MPa)
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Catatan: halaman ini merangkum proses berdasarkan kode pelatihan dan file hasil eksperimen. "
        "Nilai evaluasi testing ditampilkan dari file hasil prediksi model terbaik."
    )


# =========================================================
# FOOTER
# =========================================================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    '<p class="small-muted" style="text-align:center;">Implementasi Backpropagation Neural Network untuk Prediksi Kuat Tekan Beton</p>',
    unsafe_allow_html=True
)
