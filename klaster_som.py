import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from minisom import MiniSom
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch

print("=== SCRIPT KLASTERISASI KANSEI (3 FILE OUTPUT) ===")

import os

def get_output_dir():
    config_file = 'active_output_dir.txt'
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            return f.read().strip()
    return '../output_1'

output_dir = get_output_dir()
file_input = os.path.join(output_dir, 'hasil_kansei_bersih.csv')
file_output_som_asli = os.path.join(output_dir, 'hasil_klaster_som_asli.xlsx')
file_output_hierarki = os.path.join(output_dir, 'hasil_klaster_hierarchical.xlsx')

try:
    # 1. Membaca Data
    df = pd.read_csv(file_input)
    corpus = df['Kansei_Words'].fillna('').tolist()
    
    vectorizer = TfidfVectorizer()
    dtm_matrix = vectorizer.fit_transform(corpus)
    kata_kansei = vectorizer.get_feature_names_out()
    
    data_untuk_som = dtm_matrix.T.toarray()
    jumlah_kata, dimensi_fitur = data_untuk_som.shape

    # === TAMBAHAN KODE UNTUK MENYIMPAN DTM KE EXCEL (UNTUK LAMPIRAN) ===
    df_dtm = pd.DataFrame(dtm_matrix.toarray(), columns=kata_kansei)
    # Menambahkan kolom nama ulasan agar rapi
    df_dtm.insert(0, 'Dokumen (Ulasan)', [f"Ulasan ke-{i+1}" for i in range(len(df_dtm))])
    df_dtm.to_excel(os.path.join(output_dir, 'lampiran_dtm_matriks.xlsx'), index=False)
    print(f"-> [BERHASIL] File '{os.path.join(output_dir, 'lampiran_dtm_matriks.xlsx')}' dibuat untuk lampiran skripsi.")
    # ===================================================================

    # 2. KONFIGURASI SOM (Grid 7x7)
    ukuran_x = 7
    ukuran_y = 7
    
    # === 2. KODE TAMBAHAN: PENCARIAN PARAMETER OTOMATIS (TUNING) ===
    print("Mencari parameter SOM terbaik (Hyperparameter Tuning)...")
    
    daftar_sigma = [0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5]
    daftar_lr = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hasil_uji = []

    for sig in daftar_sigma:
        for lr in daftar_lr:
            som_test = MiniSom(x=ukuran_x, y=ukuran_y, input_len=dimensi_fitur, 
                               sigma=sig, learning_rate=lr, topology='hexagonal', random_seed=42)
            som_test.random_weights_init(data_untuk_som)
            som_test.train_random(data_untuk_som, num_iteration=20000)
            
            qe = som_test.quantization_error(data_untuk_som)
            te = som_test.topographic_error(data_untuk_som)
            hasil_uji.append({'sigma': sig, 'lr': lr, 'QE': qe, 'TE': te})

    df_hasil = pd.DataFrame(hasil_uji)
    
    # Filter: Cari yang QE-nya < 0.5 (Syarat Proposalmu)
    df_memenuhi_syarat = df_hasil[df_hasil['QE'] < 0.5]

    if not df_memenuhi_syarat.empty:
        best_params = df_memenuhi_syarat.sort_values(by='TE').iloc[0]
        print("-> [BINGO!] Parameter seimbang ditemukan!")
    else:
        best_params = df_hasil.sort_values(by=['QE', 'TE']).iloc[0]
        print("-> [INFO] Mengambil parameter paling optimal yang tersedia.")

    sigma_terbaik = best_params['sigma']
    lr_terbaik = best_params['lr']
    
    print(f"-> Sigma Terpilih : {sigma_terbaik}")
    print(f"-> LR Terpilih    : {lr_terbaik}\n")
    # ==============================================================

    # === 3. KODE TAMBAHAN: MELATIH SOM FINAL & CETAK QE TE ===
    print(f"Melatih Jaringan SOM Final ({ukuran_x}x{ukuran_y} Grid)...")
    som = MiniSom(x=ukuran_x, y=ukuran_y, input_len=dimensi_fitur, 
                  sigma=sigma_terbaik, learning_rate=lr_terbaik, topology='hexagonal', random_seed=42)
                  
    som.random_weights_init(data_untuk_som)
    som.train_random(data_untuk_som, num_iteration=20000)

    print("\n--- PERFORMA PETA SOM FINAL ---")
    print(f"Quantization Error (QE) : {som.quantization_error(data_untuk_som):.4f} (Ideal: < 0.5)")
    print(f"Topographic Error (TE)  : {som.topographic_error(data_untuk_som):.4f} (Ideal: Mendekati 0)")
    print("-------------------------------\n")
    # ==============================================================

    # === TAMBAHAN KODE UNTUK MENGHITUNG QE DAN TE ===
    print("\n--- MENGHITUNG PERFORMA PETA SOM ---")
    qe = som.quantization_error(data_untuk_som)
    te = som.topographic_error(data_untuk_som)
    
    print(f"Nilai Quantization Error (QE) : {qe:.5f}")
    print(f"Nilai Topographic Error (TE)  : {te:.5f}")
    print("------------------------------------\n")
    # ================================================

    # 3. KLASTERISASI TINGKAT 1 (SOM ASLI MURNI)
    print("\nMenyimpan hasil SOM murni...")
    hasil_som_murni = []
    for i, vektor_kata in enumerate(data_untuk_som):
        bmu = som.winner(vektor_kata)
        nama_klaster_som = f"Klaster_{bmu[0]}_{bmu[1]}"
        hasil_som_murni.append({
            'Kata Kansei': kata_kansei[i],
            'Klaster SOM (Mikro)': nama_klaster_som
        })
        
    df_som = pd.DataFrame(hasil_som_murni)
    df_rekap_som = df_som.groupby('Klaster SOM (Mikro)')['Kata Kansei'].apply(lambda x: ', '.join(x)).reset_index()
    
    # OUTPUT 1: Simpan File SOM Asli
    with pd.ExcelWriter(file_output_som_asli) as writer:
        df_rekap_som.to_excel(writer, sheet_name='Rekap SOM Asli', index=False)
        df_som.to_excel(writer, sheet_name='Data Mentah', index=False)
        
    # 4. KLASTERISASI TINGKAT 2 (HIERARCHICAL MENGGABUNGKAN SOM)
    print("Melakukan Hierarchical Clustering pada Koordinat BMU SOM Kata Kansei...")
    
    # Ambil koordinat BMU untuk masing-masing kata kansei
    koordinat_bmu = []
    for i, vektor_kata in enumerate(data_untuk_som):
        bmu = som.winner(vektor_kata)
        koordinat_bmu.append([bmu[0], bmu[1]])
    koordinat_bmu = np.array(koordinat_bmu)
    
    # Lakukan klasterisasi hirarki pada koordinat 2D BMU
    Z = sch.linkage(koordinat_bmu, method='ward')
    
    jumlah_super_klaster = 6
    label_hierarki = sch.fcluster(Z, t=jumlah_super_klaster, criterion='maxclust')
    
    hasil_hierarki = []
    for i, label in enumerate(label_hierarki):
        klaster_mikro = f"Klaster_{koordinat_bmu[i][0]}_{koordinat_bmu[i][1]}"
        super_klaster = f"Dimensi Kansei {label}"
        hasil_hierarki.append({
            'Kata Kansei': kata_kansei[i],
            'Klaster SOM (Mikro)': klaster_mikro,
            'Super Klaster (Makro)': super_klaster
        })
        
    df_hasil_hierarki = pd.DataFrame(hasil_hierarki)
    df_rekap_hierarki = df_hasil_hierarki.groupby('Super Klaster (Makro)')['Kata Kansei'].apply(lambda x: ', '.join(x)).reset_index()

    # --- TAMBAHAN KODE UNTUK RANKING BERDASARKAN KERAPATAN (PENARIKAN) ---
    # Menghitung nilai sebaran (rata-rata jarak tiap kata ke pusat klaster di peta SOM)
    sebaran_klaster = {}
    jumlah_kata_klaster = {}
    for label in range(1, jumlah_super_klaster + 1):
        idx = (label_hierarki == label)
        titik = koordinat_bmu[idx]
        super_klaster = f"Dimensi Kansei {label}"
        
        jumlah_kata_klaster[super_klaster] = len(titik)
        
        if len(titik) > 1:
            # Cari pusat klaster (centroid) berdasarkan rata-rata koordinat
            centroid = titik.mean(axis=0)
            # Hitung jarak Euclidean tiap titik ke pusat
            jarak = np.linalg.norm(titik - centroid, axis=1)
            # Ambil rata-rata jarak sebagai nilai sebaran
            rata_jarak = jarak.mean()
        else:
            # Jika hanya 1 kata, sebarannya 0 (sangat rapat karena tidak ada jarak antar kata)
            rata_jarak = 0.0
            
        sebaran_klaster[super_klaster] = rata_jarak

    # Masukkan nilai sebaran dan jumlah kata ke dataframe rekap
    df_rekap_hierarki['Jumlah Kata'] = df_rekap_hierarki['Super Klaster (Makro)'].map(jumlah_kata_klaster)
    df_rekap_hierarki['Tingkat Sebaran'] = df_rekap_hierarki['Super Klaster (Makro)'].map(sebaran_klaster)
    
    # URUTKAN:
    # 1. Tingkat Sebaran terkecil (paling rapat) menjadi ranking atas.
    # 2. Jika ada yang tingkat sebarannya sama (misal 0), utamakan yang Jumlah Katanya lebih banyak.
    df_rekap_hierarki = df_rekap_hierarki.sort_values(by=['Tingkat Sebaran', 'Jumlah Kata'], ascending=[True, False])
    
    # Berikan nomor ranking
    df_rekap_hierarki.insert(0, 'Ranking', range(1, len(df_rekap_hierarki) + 1))
    # ---------------------------------------------------------------------

    # OUTPUT 2: Simpan File Hierarchical
    with pd.ExcelWriter(file_output_hierarki) as writer:
        df_rekap_hierarki.to_excel(writer, sheet_name='Dimensi Kansei', index=False)
        df_hasil_hierarki.to_excel(writer, sheet_name='Data Lengkap', index=False)

    # 5. VISUALISASI PETA SOM (HEXAGONAL)
    from matplotlib.patches import RegularPolygon
    fig, ax = plt.subplots(figsize=(14, 12))
    
    distance_map = som.distance_map()
    
    # Menambahkan hexagon
    for r in range(ukuran_y):
        for c in range(ukuran_x):
            # Posisi x dan y untuk grid hexagonal
            x_pos = c + 0.5 * (r % 2)
            y_pos = r * np.sqrt(3) / 2
            
            # Nilai jarak untuk warna hexagon
            val = distance_map[c, r]
            
            hex_patch = RegularPolygon((x_pos, y_pos), numVertices=6, radius=1/np.sqrt(3), 
                                       orientation=np.radians(30), 
                                       facecolor=plt.cm.jet(val), 
                                       edgecolor='gray', alpha=0.8)
            ax.add_patch(hex_patch)

    # Tambahkan colorbar
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(vmin=distance_map.min(), vmax=distance_map.max()))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='Jarak Antar Klaster (U-Matrix)')

    pemetaan_kata = {}
    for i, vektor in enumerate(data_untuk_som):
        w = som.winner(vektor)
        if w not in pemetaan_kata:
            pemetaan_kata[w] = []
        pemetaan_kata[w].append(kata_kansei[i])

    for posisi, daftar_kata in pemetaan_kata.items():
        teks_label = '\n'.join(daftar_kata[:4])
        if len(daftar_kata) > 4:
            teks_label += f"\n(+{len(daftar_kata)-4} kata)" 
            
        c, r = posisi[0], posisi[1]
        x_pos = c + 0.5 * (r % 2)
        y_pos = r * np.sqrt(3) / 2
            
        ax.text(x_pos, y_pos, teks_label,
                ha='center', va='center', 
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='round,pad=0.3'), 
                fontsize=9, fontweight='bold', color='black')

    plt.title(f"Peta Kansei Kemasan Matcha (Grid {ukuran_x}x{ukuran_y} Hexagonal)", fontsize=15, pad=15)
    
    # Atur batasan sumbu
    ax.set_aspect('equal')
    ax.set_xlim(-1, ukuran_x + 0.5)
    ax.set_ylim(-1, ukuran_y * np.sqrt(3)/2 + 0.5)
    ax.axis('off') # Sembunyikan sumbu karena grid sudah hexagonal
    
    # OUTPUT 3: Simpan Gambar
    plt.savefig(os.path.join(output_dir, 'peta_som_matcha_final.png'), dpi=300, bbox_inches='tight')

    print(f"\n[SUKSES] 3 File berhasil dibuat:")
    print(f"1. {file_output_som_asli} (Hasil SOM Murni)")
    print(f"2. {file_output_hierarki} (Hasil Penggabungan Dimensi)")
    print(f"3. peta_som_matcha_final.png (Gambar)")
    
    print("\n--- RINGKASAN 6 DIMENSI KANSEI ---")
    for idx, row in df_rekap_hierarki.iterrows():
        print(f"{row['Super Klaster (Makro)']}: {row['Kata Kansei']}")

except Exception as e:
    print(f"\n[ERROR] Terjadi kesalahan: {e}")