import pandas as pd
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt # Tambahan library untuk grafik

# ==========================================
# 1. MEMBACA DATA (PASTIKAN NAMA FILE SESUAI)
# ==========================================
nama_file_x = 'sample_morfologi_raw _update.xlsx' 
nama_file_y = 'data_kuesioner_asli.xlsx'

# Membaca data
df_x_raw = pd.read_excel(nama_file_x)
df_y_raw = pd.read_excel(nama_file_y)

# ==========================================
# 2. PENGGABUNGAN DATA & ONE-HOT ENCODING
# ==========================================
kolom_y_target = ['Sample Number', 'Ergonomi', 'Atraktif', 'Tangguh', 'Premium', 'Minimalis']
df_y_filter = df_y_raw[kolom_y_target]

df_merged = pd.merge(df_x_raw, df_y_filter, on='Sample Number')

kolom_abaikan = ['Sample Number', 'Sample Name', 'Ergonomi', 'Atraktif', 'Tangguh', 'Premium', 'Minimalis']
kolom_x = [col for col in df_merged.columns if col not in kolom_abaikan]

X_raw = df_merged[kolom_x]
Y = df_merged[['Ergonomi', 'Atraktif', 'Tangguh', 'Premium', 'Minimalis']]

# Mengubah teks morfologi menjadi angka biner 0 dan 1 (One-Hot Encoding)
X_encoded = pd.get_dummies(X_raw)

# ==========================================
# 3. PROSES ALGORITMA PLS REGRESSION
# ==========================================
pls = PLSRegression(n_components=2)
pls.fit(X_encoded, Y)

# Menghitung R-Squared (R2) dan RMSE
Y_pred = pls.predict(X_encoded)
r2_scores = r2_score(Y, Y_pred, multioutput='raw_values')
rmse_scores = np.sqrt(mean_squared_error(Y, Y_pred, multioutput='raw_values'))

df_evaluasi = pd.DataFrame({
    'Dimensi Kansei': Y.columns,
    'R-Squared': r2_scores,
    'Persentase Pengaruh': [f"{r*100:.2f}%" for r in r2_scores],
    'RMSE (Tingkat Error)': rmse_scores
})

print("\n=== EVALUASI MODEL (R-SQUARE & RMSE) ===")
print(df_evaluasi.to_string(index=False))

# ==========================================
# 4. MENGHITUNG KOEFISIEN & VIP SCORE
# ==========================================
df_koefisien = pd.DataFrame(pls.coef_.T, index=X_encoded.columns, columns=Y.columns)

def calculate_vip(model):
    t = model.x_scores_
    w = model.x_weights_
    q = model.y_loadings_
    p, h = w.shape
    vips = np.zeros((p,))
    s = np.diag(t.T @ t @ q.T @ q).reshape(h, -1)
    total_s = np.sum(s)
    for i in range(p):
        weight = np.array([ (w[i, j] / np.linalg.norm(w[:, j]))**2 for j in range(h) ])
        vips[i] = np.sqrt(p * (s.T @ weight) / total_s)
    return vips

nilai_vip = calculate_vip(pls)
df_vip = pd.DataFrame({'Elemen Desain': X_encoded.columns, 'Skor VIP': nilai_vip})
df_vip = df_vip.sort_values(by='Skor VIP', ascending=False)

# ==========================================
# 5. CETAK REKOMENDASI & BUAT GRAFIK KOEFISIEN
# ==========================================
print("\n=== REKOMENDASI ELEMEN DESAIN TERBAIK (VIP > 1) ===")
rekomendasi_list = []

for kansei in Y.columns:
    print(f"\n🎯 Elemen Positif untuk kesan {kansei.upper()}:")
    df_eval = pd.DataFrame({
        'Elemen': X_encoded.columns,
        'Koefisien': df_koefisien[kansei].values,
        'VIP': nilai_vip
    })
    
    # Filter dan cetak elemen terbaik ke terminal
    elemen_terpilih = df_eval[(df_eval['VIP'] > 1.0) & (df_eval['Koefisien'] > 0)]
    elemen_terpilih = elemen_terpilih.sort_values(by='Koefisien', ascending=False).head(3)
    
    for _, row in elemen_terpilih.iterrows():
        elemen_bersih = row['Elemen'].strip()
        print(f"  ✅ {elemen_bersih} (Koefisien: +{row['Koefisien']:.4f}, VIP: {row['VIP']:.2f})")
        rekomendasi_list.append({
            'Dimensi Kansei': kansei,
            'Elemen Rekomendasi': elemen_bersih,
            'Skor Koefisien Positif': row['Koefisien'],
            'Skor VIP': row['VIP']
        })
    print("-" * 50)

   # ---------------------------------------------------------
    # TAMBAHAN KODE: MEMBUAT GRAFIK KOEFISIEN UNTUK SETIAP DIMENSI
    # ---------------------------------------------------------
    # 1. Perbesar ukuran canvas (tinggi diubah dari 8 menjadi 14 agar batang tidak berdesakan)
    plt.figure(figsize=(10, 14)) 
    
    df_coef_sorted = df_eval.sort_values(by='Koefisien', ascending=True)
    colors = ['green' if c > 0 else 'red' for c in df_coef_sorted['Koefisien']]
    
    bars = plt.barh(df_coef_sorted['Elemen'], df_coef_sorted['Koefisien'], color=colors, edgecolor='black')
    
    # 2. Perlebar batas sumbu X agar angka teks tidak menabrak label Y atau tepi gambar
    min_val = df_coef_sorted['Koefisien'].min()
    max_val = df_coef_sorted['Koefisien'].max()
    plt.xlim(min_val - 0.03, max_val + 0.03) 
    
    for bar in bars:
        width = bar.get_width()
        # Geser posisi teks dengan jarak yang aman (0.005)
        label_x_pos = width + (0.005 if width > 0 else -0.005) 
        plt.text(label_x_pos, bar.get_y() + bar.get_height()/2, 
                 f'{width:.3f}', va='center', ha='left' if width > 0 else 'right', 
                 fontsize=8, color='black', fontweight='bold') # Font angka dikecilkan jadi 8
        
    plt.title(f'Koefisien Regresi PLS - Kesan {kansei.upper()}', fontsize=14, fontweight='bold')
    plt.xlabel('Nilai Koefisien', fontsize=12)
    plt.ylabel('Elemen Desain (Morfologi)', fontsize=12)
    
    # 3. Perkecil ukuran font label elemen agar tidak saling tumpang tindih
    plt.yticks(fontsize=8)
    
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.axvline(0, color='black', linewidth=1.5) 
    
    plt.tight_layout()
    
    # 4. Tambahkan bbox_inches='tight' agar teks elemen yang panjang tidak terpotong saat disimpan
    nama_file_gambar = f'Grafik_Koefisien_{kansei}.png'
    plt.savefig(nama_file_gambar, dpi=300, bbox_inches='tight')
    plt.close() 
    # ---------------------------------------------------------

df_rekomendasi = pd.DataFrame(rekomendasi_list)

# ==========================================
# 6. EXPORT SEMUA HITUNGAN KE EXCEL
# ==========================================
with pd.ExcelWriter('Hasil_Analisis_PLSR.xlsx') as writer:
    df_evaluasi.to_excel(writer, sheet_name='1_R-Square', index=False)
    df_koefisien.to_excel(writer, sheet_name='2_Koefisien_Beta')
    df_vip.to_excel(writer, sheet_name='3_VIP_Score', index=False)
    df_rekomendasi.to_excel(writer, sheet_name='4_Rekomendasi_Akhir', index=False)

print("\n[SUKSES] Semua hasil perhitungan diekspor ke 'Hasil_Analisis_PLSR.xlsx'")
print("[SUKSES] 5 File gambar Grafik Koefisien (.png) telah berhasil dibuat di folder yang sama!")