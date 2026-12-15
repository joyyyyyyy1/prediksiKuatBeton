# 1. IMPORT LIBRARY

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score



# 2. MEMBACA DATASET

df = pd.read_excel(
    r"C:\latihan vsc\projek3\Concrete_Data.xls"
)

print("LIMA DATA PERTAMA:")
print(df.head())

print("\nUKURAN DATASET:")
print(df.shape)

print("\nINFORMASI DATASET:")
df.info()

# 3. PEMERIKSAAN MISSING VALUE

print("\nJUMLAH MISSING VALUE:")
print(df.isnull().sum())

print("\nTOTAL MISSING VALUE:")
print(df.isnull().sum().sum())

missing_percentage = (
    df.isnull().sum() / len(df)
) * 100

print("\nPERSENTASE MISSING VALUE:")
print(missing_percentage)

# Jika ditemukan missing value, hentikan proses
# agar penanganannya tidak dilakukan secara sembarangan.

if df.isnull().sum().sum() > 0:
    raise ValueError(
        "Ditemukan missing value. "
        "Periksa dan tentukan metode penanganannya terlebih dahulu."
    )

# 4. PEMERIKSAAN DAN PENANGANAN DATA DUPLIKAT

jumlah_duplikat = df.duplicated().sum()

print("\nJUMLAH DATA DUPLIKAT:")
print(jumlah_duplikat)

# Menghapus baris yang identik pada seluruh kolom
df = df.drop_duplicates().copy()

print("\nJUMLAH DATA SETELAH MENGHAPUS DUPLIKAT:")
print(df.shape)

print("Sisa data duplikat:", df.duplicated().sum())


# 5. PEMERIKSAAN TIPE DATA DAN ENCODING

print("\nTIPE DATA SETELAH CLEANING:")
print(df.dtypes)

# Memeriksa kolom kategorikal
kolom_kategorikal = df.select_dtypes(
    include=['object', 'category']
).columns.tolist()

print("\nKOLOM KATEGORIKAL:")
print(kolom_kategorikal)

# Encoding jika ditemukan kolom kategorikal
if len(kolom_kategorikal) > 0:

    df = pd.get_dummies(
        df,
        columns=kolom_kategorikal,
        dtype=int
    )

    print("Encoding berhasil dilakukan.")

else:
    print("Encoding tidak diperlukan karena semua kolom numerik.")


# 6. MEMISAHKAN FITUR (X) DAN TARGET (Y)

# Kolom terakhir merupakan target kuat tekan beton
target = df.columns[-1]

X = df.drop(columns=[target])
y = df[target]

print("\nFITUR (X):")
print(X.columns.tolist())

print("\nTARGET (Y):")
print(target)

print("\nJUMLAH FITUR:", X.shape[1])

# 7. MEMBAGI DATASET 70% : 15% : 15%

# Tahap pertama: 70% training dan 30% sementara
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

# Tahap kedua: membagi 30% sementara menjadi
# 15% validation dan 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42
)

print("\nPEMBAGIAN DATASET:")
print("Training   :", X_train.shape[0])
print("Validation :", X_val.shape[0])
print("Testing    :", X_test.shape[0])

print("\nPERSENTASE PEMBAGIAN:")
print("Training   :", len(X_train) / len(df) * 100, "%")
print("Validation :", len(X_val) / len(df) * 100, "%")
print("Testing    :", len(X_test) / len(df) * 100, "%")


# 8. DETEKSI OUTLIER MENGGUNAKAN IQR

hasil_outlier = []

for kolom in X_train.columns:

    Q1 = X_train[kolom].quantile(0.25)
    Q3 = X_train[kolom].quantile(0.75)

    IQR = Q3 - Q1

    batas_bawah = Q1 - 1.5 * IQR
    batas_atas = Q3 + 1.5 * IQR

    jumlah = (
        (X_train[kolom] < batas_bawah) |
        (X_train[kolom] > batas_atas)
    ).sum()

    hasil_outlier.append({
        'Kolom': kolom,
        'Q1': Q1,
        'Q3': Q3,
        'IQR': IQR,
        'Batas Bawah': batas_bawah,
        'Batas Atas': batas_atas,
        'Jumlah Outlier': jumlah
    })

tabel_outlier = pd.DataFrame(hasil_outlier)

print("\nHASIL DETEKSI OUTLIER DATA TRAINING:")
print(tabel_outlier.to_string(index=False))

# 9. VISUALISASI OUTLIER

for kolom in X_train.columns:

    plt.figure(figsize=(8, 3))

    sns.boxplot(x=X_train[kolom])

    plt.title(f'Boxplot {kolom}')
    plt.show()


# 10. PENANGANAN OUTLIER MENGGUNAKAN IQR CAPPING

# Pilihan: True untuk melakukan capping
# False untuk mempertahankan seluruh nilai ekstrem

CAP_OUTLIERS = True

# Kolom yang dipilih untuk capping berdasarkan
# hasil pemeriksaan awal dataset.
# Age dipertahankan karena umur beton yang tinggi
# dapat merupakan pengamatan yang valid.
# Target juga tidak dilakukan capping.

kolom_capping = [
    'Blast Furnace Slag (component 2)(kg in a m^3 mixture)',
    'Water  (component 4)(kg in a m^3 mixture)',
    'Superplasticizer (component 5)(kg in a m^3 mixture)',
    'Fine Aggregate (component 7)(kg in a m^3 mixture)'
]

# Menyimpan batas IQR dari data training
batas_iqr = {}

for kolom in kolom_capping:

    if kolom not in X_train.columns:
        continue

    Q1 = X_train[kolom].quantile(0.25)
    Q3 = X_train[kolom].quantile(0.75)

    IQR = Q3 - Q1

    batas_bawah = Q1 - 1.5 * IQR
    batas_atas = Q3 + 1.5 * IQR

    batas_iqr[kolom] = (
        batas_bawah,
        batas_atas
    )


# Menerapkan batas yang sama pada ketiga dataset
if CAP_OUTLIERS:

    for kolom, (bawah, atas) in batas_iqr.items():

        X_train[kolom] = X_train[kolom].clip(
            lower=bawah,
            upper=atas
        )

        X_val[kolom] = X_val[kolom].clip(
            lower=bawah,
            upper=atas
        )

        X_test[kolom] = X_test[kolom].clip(
            lower=bawah,
            upper=atas
        )

    print("\nPenanganan outlier selesai.")

else:
    print("\nOutlier dipertahankan.")

# 11. FEATURE SCALING MENGGUNAKAN STANDARD SCALER

# Scaling fitur X
scaler_X = StandardScaler()

# Fit hanya menggunakan data training
X_train_scaled = scaler_X.fit_transform(X_train)

# Validation dan testing hanya menggunakan transform
X_val_scaled = scaler_X.transform(X_val)

X_test_scaled = scaler_X.transform(X_test)


# Scaling target Y untuk membantu pelatihan BPNN
scaler_y = StandardScaler()

y_train_scaled = scaler_y.fit_transform(
    y_train.to_numpy().reshape(-1, 1)
).ravel()

y_val_scaled = scaler_y.transform(
    y_val.to_numpy().reshape(-1, 1)
).ravel()

print("\nFEATURE SCALING SELESAI.")

# 12. MEMERIKSA HASIL FEATURE SCALING

print("\nRATA-RATA FITUR TRAINING SETELAH SCALING:")
print(pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
).mean().round(4))

print("\nSTANDAR DEVIASI FITUR TRAINING:")
print(pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
).std().round(4))


# ==========================================================
# 13. EKSPERIMEN TIGA MODEL BPNN
# ==========================================================

# Menentukan tiga arsitektur hidden layer
arsitektur_model = {
    'Model 1 (8)': (8,),
    'Model 2 (16-8)': (16, 8),
    'Model 3 (32-16-8)': (32, 16, 8)
}

# Menyimpan model dan hasil evaluasi
daftar_model = {}
hasil_eksperimen = []

# Melakukan eksperimen untuk setiap arsitektur
for nama_model, hidden_layer in arsitektur_model.items():

    print("\n" + "=" * 55)
    print("EKSPERIMEN:", nama_model)
    print("ARSITEKTUR:", hidden_layer)
    print("=" * 55)

    # Membuat model BPNN
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer,
        activation='relu',
        solver='adam',
        learning_rate_init=0.001,
        max_iter=1000,
        random_state=42,
        early_stopping=False
    )

    # Melatih model menggunakan data training
    model.fit(
        X_train_scaled,
        y_train_scaled
    )

    # Prediksi data validation
    prediksi_val_scaled = model.predict(
        X_val_scaled
    )

    # Mengembalikan prediksi ke satuan MPa
    prediksi_val = scaler_y.inverse_transform(
        prediksi_val_scaled.reshape(-1, 1)
    ).ravel()

    # Menghitung metrik evaluasi validation
    mae = mean_absolute_error(
        y_val,
        prediksi_val
    )

    mse = mean_squared_error(
        y_val,
        prediksi_val
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_val,
        prediksi_val
    )

    # Menyimpan model
    daftar_model[nama_model] = model

    # Menyimpan hasil evaluasi
    hasil_eksperimen.append({
        'Model': nama_model,
        'Hidden Layer': str(hidden_layer),
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2 Score': r2
    })

    print("MAE      :", mae)
    print("MSE      :", mse)
    print("RMSE     :", rmse)
    print("R2 Score :", r2)


# ==========================================================
# 14. MEMBANDINGKAN HASIL TIGA MODEL
# ==========================================================

tabel_hasil = pd.DataFrame(hasil_eksperimen)

# Mengurutkan berdasarkan RMSE terkecil
tabel_hasil = tabel_hasil.sort_values(
    by='RMSE',
    ascending=True
).reset_index(drop=True)

print("\n" + "=" * 65)
print("PERBANDINGAN HASIL TIGA MODEL BPNN")
print("=" * 65)

print(tabel_hasil.to_string(index=False))


# ==========================================================
# 15. MENENTUKAN MODEL TERBAIK
# ==========================================================

# Model terbaik dipilih berdasarkan RMSE validation terkecil
nama_model_terbaik = tabel_hasil.loc[0, 'Model']

model_terbaik = daftar_model[nama_model_terbaik]

print("\nMODEL TERBAIK:")
print(nama_model_terbaik)

print("\nARSITEKTUR TERBAIK:")
print(model_terbaik.hidden_layer_sizes)

print("\nNILAI RMSE VALIDATION TERBAIK:")
print(tabel_hasil.loc[0, 'RMSE'])


# ==========================================================
# 16. EVALUASI AKHIR MODEL TERBAIK PADA DATA TESTING
# ==========================================================

# Testing hanya dilakukan pada model yang terpilih
prediksi_test_scaled = model_terbaik.predict(
    X_test_scaled
)

# Mengembalikan prediksi ke satuan MPa
prediksi_test = scaler_y.inverse_transform(
    prediksi_test_scaled.reshape(-1, 1)
).ravel()

# Menghitung evaluasi testing
mae_test = mean_absolute_error(
    y_test,
    prediksi_test
)

mse_test = mean_squared_error(
    y_test,
    prediksi_test
)

rmse_test = np.sqrt(mse_test)

r2_test = r2_score(
    y_test,
    prediksi_test
)

print("\n" + "=" * 55)
print("HASIL EVALUASI AKHIR MODEL TERBAIK")
print("=" * 55)

print("Model Terbaik :", nama_model_terbaik)
print("MAE           :", mae_test)
print("MSE           :", mse_test)
print("RMSE          :", rmse_test)
print("R2 Score      :", r2_test)


# ==========================================================
# 17. MENYIMPAN HASIL PERBANDINGAN MODEL
# ==========================================================

tabel_hasil.to_excel(
    'Perbandingan_3_Model_BPNN.xlsx',
    index=False
)

# Menyimpan hasil prediksi testing
hasil_prediksi = pd.DataFrame({
    'Aktual (MPa)': y_test.to_numpy(),
    'Prediksi (MPa)': prediksi_test
})

hasil_prediksi['Error'] = (
    hasil_prediksi['Aktual (MPa)'] -
    hasil_prediksi['Prediksi (MPa)']
).abs()

hasil_prediksi.to_excel(
    'Hasil_Prediksi_Model_Terbaik.xlsx',
    index=False
)

print("\nHasil eksperimen berhasil disimpan.")

# Menyimpan model dan scaler
paket_model = {
    'model': model_terbaik,
    'scaler_X': scaler_X,
    'scaler_y': scaler_y,
    'fitur': X.columns.tolist(),
    'nama_model': nama_model_terbaik,
    'batas_iqr': batas_iqr if CAP_OUTLIERS else {},
    'cap_outliers': CAP_OUTLIERS
}

joblib.dump(
    paket_model,
    'Model_BPNN_Terbaik.pkl'
)

print("Model terbaik berhasil disimpan.")