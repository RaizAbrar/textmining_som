import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

print("=== SCRIPT STATISTIK KANSEI (DENGAN 2 OUTPUT FILE) ===")

import os

def get_output_dir():
    config_file = 'active_output_dir.txt'
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            return f.read().strip()
    return '../output_1'

output_dir = get_output_dir()
file_input = os.path.join(output_dir, 'hasil_kansei_kemasan.csv') 

# --- NAMA FILE OUTPUT ---
# 1. Output Kotor (Masih ada kata dengan TF = 1)
file_csv_kotor = os.path.join(output_dir, 'hasil_kansei_kotor.csv')
file_excel_kotor = os.path.join(output_dir, 'statistik_kansei_kotor.xlsx')

# 2. Output Bersih (Outlier sudah dibuang, siap untuk SOM)
file_csv_bersih = os.path.join(output_dir, 'hasil_kansei_bersih.csv') 
file_excel_bersih = os.path.join(output_dir, 'statistik_kansei_bersih.xlsx')

# --- DAFTAR HITAM KATA SILUMAN & DOMINAN ---
kata_siluman = [
    'aman', 'rapi', 'rapih', 'packaging', 'kemas',
    'sehat', 'akhir', 'muas', 'lama', 'biasa', 'pahit', 'lain', 'cepat', 'pasti', 
    'jauh', 'kecewa', 'sedia', 'benar', 'depan', 'bagus', 'asli', 'enak', 'makas', 
    'jelas', 'wangi', 'baru', 'betul', 'kaya', 'penting', 'tenang', 'umum', 'sayang', 
    'puas', 'awal', 'coklat', 'nikmat', 'wajar', 'murah', 'ragu', 'layak', 'mahal', 
    'manis', 'ajar', 'alami', 'apik', 'aling', 'dekat', 'lancar', 'lambat', 'halal', 
    'habis', 'favorit', 'gurih', 'kadaluarsa', 'kurang', 'masam', 'lemah', 'lidah', 
    'repot', 'pribadi', 'salah', 'senang', 'siap', 'segar', 'unggul', 'utama', 'yakin', 
    'nyata', 'liat', 'beda', 'baik'
]

try:
    # 1. Membaca data CSV mentah
    df = pd.read_csv(file_input)
    corpus_mentah = df['Kansei_Words'].fillna('').tolist()
    
    # 2. TAHAP 1: Membersihkan kata dominan & siluman saja
    corpus_tahap1 = []
    for teks in corpus_mentah:
        kata_terpilih = [w for w in teks.split() if w not in kata_siluman]
        corpus_tahap1.append(" ".join(kata_terpilih))
        
    # Menyimpan Data KOTOR (untuk lampiran sebelum outlier dibuang)
    df_kotor = df.copy()
    df_kotor['Kansei_Words'] = corpus_tahap1
    df_kotor = df_kotor[df_kotor['Kansei_Words'].str.strip() != '']
    df_kotor.to_csv(file_csv_kotor, index=False)
    
    # Menghitung Statistik untuk Data KOTOR
    corpus_kotor_list = df_kotor['Kansei_Words'].tolist()
    cv_kotor = CountVectorizer()
    tf_matrix_kotor = cv_kotor.fit_transform(corpus_kotor_list)
    kata_kansei_kotor = cv_kotor.get_feature_names_out()
    tf_sum_kotor = tf_matrix_kotor.sum(axis=0).A1 

    tv_kotor = TfidfVectorizer()
    tfidf_matrix_kotor = tv_kotor.fit_transform(corpus_kotor_list)
    tfidf_sum_kotor = tfidf_matrix_kotor.sum(axis=0).A1

    df_hasil_kotor = pd.DataFrame({'Kata Kansei': kata_kansei_kotor, 'TF': tf_sum_kotor, 'TF-IDF': tfidf_sum_kotor})
    df_hasil_kotor = df_hasil_kotor.sort_values(by='TF', ascending=False).reset_index(drop=True)
    df_hasil_kotor['TF-IDF'] = df_hasil_kotor['TF-IDF'].round(3)
    df_hasil_kotor.to_excel(file_excel_kotor, index=False)
    
    print(f"[SUKSES 1] File KOTOR (sebelum outlier dibuang) disimpan ke '{file_excel_kotor}'")

    # 3. TAHAP 2: DETEKSI & BUANG KATA OUTLIER (TF = 1)
    kata_jarang = [kata_kansei_kotor[i] for i in range(len(kata_kansei_kotor)) if tf_sum_kotor[i] <= 1]
    print(f"-> Membuang {len(kata_jarang)} kata outlier (Kata yang cuma disebut 1x / TF-IDF < 1.0)...")
    
    import re

    # Fungsi penggabungan sinonim aktif (Level 2)
    def gabung_sinonim_aktif(teks):
        if not teks:
            return ""
        # kokoh + kuat -> kokoh
        teks = re.sub(r'\bkuat\b', 'kokoh', str(teks))
        # lecet + penyok -> cacat
        teks = re.sub(r'\blecet\b', 'cacat', str(teks))
        teks = re.sub(r'\bpenyok\b', 'cacat', str(teks))
        return teks

    corpus_bersih = []
    for teks in corpus_tahap1:
        kata_terpilih = [w for w in teks.split() if w not in kata_jarang]
        teks_gabung = gabung_sinonim_aktif(" ".join(kata_terpilih))
        corpus_bersih.append(teks_gabung)

    # Menyimpan Data BERSIH (Final untuk SOM)
    df_bersih = df.copy()
    df_bersih['Kansei_Words'] = corpus_bersih
    df_bersih = df_bersih[df_bersih['Kansei_Words'].str.strip() != '']
    df_bersih.to_csv(file_csv_bersih, index=False)
    
    # Menghitung Statistik untuk Data BERSIH
    corpus_bersih_list = df_bersih['Kansei_Words'].tolist()
    
    cv_bersih = CountVectorizer()
    tf_matrix_bersih = cv_bersih.fit_transform(corpus_bersih_list)
    kata_kansei_bersih = cv_bersih.get_feature_names_out()
    tf_sum_bersih = tf_matrix_bersih.sum(axis=0).A1 

    tv_bersih = TfidfVectorizer()
    tfidf_matrix_bersih = tv_bersih.fit_transform(corpus_bersih_list)
    tfidf_sum_bersih = tfidf_matrix_bersih.sum(axis=0).A1

    df_hasil_bersih = pd.DataFrame({'Kata Kansei': kata_kansei_bersih, 'TF': tf_sum_bersih, 'TF-IDF': tfidf_sum_bersih})
    df_hasil_bersih = df_hasil_bersih.sort_values(by='TF', ascending=False).reset_index(drop=True)
    df_hasil_bersih['TF-IDF'] = df_hasil_bersih['TF-IDF'].round(3)
    df_hasil_bersih.to_excel(file_excel_bersih, index=False)
    
    print(f"[SUKSES 2] File BERSIH (tanpa outlier) disimpan ke '{file_excel_bersih}'\n")
    print(f"Statistik Final: Total Kata Bersih yang siap diklaster = {len(df_hasil_bersih)} kata.")

except Exception as e:
    print(f"\n[ERROR] Terjadi kesalahan: {e}")