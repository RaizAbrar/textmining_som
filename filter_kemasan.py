import pandas as pd
import re
import stanza
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

print("=== SCRIPT 3: PREPROCESSING & EKSTRAKSI KANSEI (MATCHA) ===")

# 1. Inisialisasi Stanza untuk Bahasa Indonesia (Ekstraksi Kata Sifat)
print("Memuat model AI NLP Stanza...")
try:
    nlp = stanza.Pipeline('id', processors='tokenize,pos,lemma', use_gpu=False)
except:
    print("Mendownload model Stanza (Hanya sekali)...")
    stanza.download('id')
    nlp = stanza.Pipeline('id', processors='tokenize,pos,lemma', use_gpu=False)

# 2. Inisialisasi Sastrawi (Stopwords & Stemming)
stopword_factory = StopWordRemoverFactory()
stemmer_factory = StemmerFactory()
stemmer = stemmer_factory.create_stemmer()

# --- KAMUS NORMALISASI (UPDATE) ---
kamus_normalisasi = {
    "rapiih": "rapi", "rapiii": "rapi", "rapiiiiiii": "rapi",
    "baguss": "bagus", "baguuus": "bagus", "bahus": "bagus", "bgs": "bagus",
    "mantaap": "mantap", "mantab": "mantap",
    "cpt": "cepat", "cepet": "cepat",
    "higenis": "higienis", "hiegenis": "higienis",
    "rapet": "rapat", "padet": "padat",
    "tebel": "tebal", "seger": "segar",
    "enakk": "enak", "maniiiis": "manis",
    "lucuu": "lucu", "bublewrap": "bubble",
    "bnyak": "banyak", "dalem": "dalam", "elegant": "elegan",
    "nyampe": "sampai", "prakttis": "praktis", "ragukam": "ragu",
    "recomended": "rekomendasi", "recommended": "rekomendasi",
    
    # --- TAMBAHAN DARI DATA MATCHA ---
    "pait": "pahit",
    "sampe": "sampai",
    "udh": "sudah",
    "sdh": "sudah",
    "blm": "belum",
    "jg": "juga",
    "bgt": "banget",
    "tp": "tapi",
    "gitu": "begitu",
    "bener": "benar",
    "makasih": "terimakasih",
    "thanks": "terimakasih"
}

# --- KAMUS NORMALISASI (MENGGANTI KATA TYPO/SLANG MENJADI KATA BAKU) ---
kamus_normalisasi = {
    "rapiih": "rapi", "rapiii": "rapi", "rapiiiiiii": "rapi",
    "baguss": "bagus", "baguuus": "bagus", "bahus": "bagus", "bgs": "bagus",
    "mantaap": "mantap", "mantab": "mantap",
    "cpt": "cepat", "cepet": "cepat",
    "higenis": "higienis", "hiegenis": "higienis",
    "rapet": "rapat", "padet": "padat",
    "tebel": "tebal", "seger": "segar",
    "enakk": "enak", "maniiiis": "manis",
    "lucuu": "lucu", "bublewrap": "bubble",
    "bnyak": "banyak", "dalem": "dalam", "elegant": "elegan",
    "nyampe": "sampai", "prakttis": "praktis", "ragukam": "ragu",
    "recomended": "rekomendasi", "recommended": "rekomendasi",
    "pait": "pahit", "sampe": "sampai", "udh": "sudah", "sdh": "sudah",
    "blm": "belum", "jg": "juga", "bgt": "banget", "tp": "tapi",
    "gitu": "begitu", "bener": "benar", "makasih": "terimakasih",
    "thanks": "terimakasih", "makas": "terimakasih", "tital": "total",
    "wukses": "sukses",
    "simple": "simpel", "minim": "minimal"
}

# --- DAFTAR KATA STOPWORDS ULTIMATE (UPDATE FINAL KEMASAN MATCHA) ---
custom_stopwords = stopword_factory.get_stop_words() + [
    # 1. Stopwords Umum & Slang E-Commerce
    'yg', 'dgn', 'dr', 'kalo', 'nya', 'banget', 'sih', 'tokopedia', 'seller', 
    'barang', 'produk', 'beli', 'pesan', 'kirim', 'penting', 'oke', 'ok', 'bagus', 'banyak', 'gin',
    'sesuai', 'coba', 'aja', 'cuma', 'gitu', 'sangat', 'sedikit', 'cukup', 'kurang', 'lebih', 'terlalu',
    
    # 2. Kata Benda Terkait Matcha
    'matcha', 'maca', 'teh', 'hijau', 'bubuk', 'powder', 'rasa', 'air', 'susu', 'latte', 'tea', 'green',
    
    # 3. Rasa, Aroma, Bahan & Tubuh (DIPERBARUI)
    'pahit', 'manis', 'enak', 'sedap', 'gurih', 'wangi', 'nikmat', 'segar', 'getir', 'masam', 'stevia', 
    'krimer', 'kelor', 'junkfood', 'coklat', 'panas', 'cair', 'tawar', 'creamy', 'floral', 'harum', 
    'dingin', 'hangat', 'mual', 'kelat', 'sepat', 'umami', 'lezat', 'aroma', 'minum', 'bikin', 'sehat',
    'habis', 'sengak', 'lidah', 'halal', 'alami',
    
    # 4. Kualitas Bubuk & Identitas Produk
    'murni', 'organik', 'original', 'biru', 'gelap', 'cerah', 'bening', 'kental', 'halus', 'kasar', 
    'herbal', 'premium', 'ceremonial', 'warna', 'pucat', 'terang', 'pekat', 'fresh', 'encer', 
    'expired', 'exp', 'kadaluarsa', 'kadaluwarsa',
    
    # 5. Pelayanan, Harga & Waktu (DIPERBARUI)
    'lama', 'cepat', 'cepar', 'lambat', 'telat', 'lelet', 'lancar', 'gratis', 'laris', 'affordable', 
    'mahal', 'murah', 'diskon', 'pelit', 'responsive', 'responsif', 'komunikatif', 'proaktif', 'ramah', 
    'online', 'santai', 'mudah', 'terjangkau', 'amanah', 'kurir', 'penjual', 'respon', 'proses', 
    'datang', 'selamat', 'fast', 'lamban', 'hemat', 'ekonomis', 'akhir', 'awal', 'modal',
    
    # 6. Emosi, Evaluasi Subjektif & Kepuasan (DIPERBARUI)
    'baik', 'baikk', 'baek', 'bagusss', 'keren', 'top', 'overall', 'muas', 'puas', 'kecewa', 'senang', 
    'sedih', 'kaget', 'ragu', 'yakin', 'nyaman', 'lega', 'kagum', 'kuatir', 'nyesel', 'pusing', 'sakit', 
    'benar', 'betul', 'salah', 'biasa', 'tepat', 'nyata', 'jauh', 'kaya', 'langsung', 'jujur', 'mirip', 
    'wajar', 'konsisten', 'jelas', 'sayang', 'dominan', 'pasti', 'jarang', 'sempurna', 'real', 
    'layak', 'asli', 'parah', 'akurat', 'akal', 'istimewa', 'jelek', 'apik', 'berani', 'umum', 'aneh', 
    'profesional', 'favorit', 'koperatif', 'excellent', 'lebay', 'ciamik', 'toleran', 'helpful', 
    'mantaps', 'manjur', 'persis', 'siap', 'sipp', 'rugi', 'buruk', 'sengaja', 'spesial', 'utama', 'unggul', 
    'cocok', 'pas', 'lumayan', 'suka', 'mantap', 'mantab', 'good', 'super', 'terbaik', 'joss', 'mantul',
    'sabar', 'tenang', 'doyan', 'sibuk', 'makas',
    
    # 7. Loyalitas, Niat Pembeli & Waktu
    'pertama', 'baru', 'repeat', 'rekomended', 'rekomendasi', 'recommend', 'rutin', 
    'perdana', 'bakal', 'langgan', 'setia', 'sentosa', 'kemarin', 'langgenan', 'langgeng',
    
    # 8. Noise, Ekspresi, Kata Keterangan (DIPERBARUI)
    'aamiin', 'alhamdulil', 'alhamdulillah', 'duper', 'gokil', 'yahud', 'thank', 'terimakasih', 'sukses', 
    'bismillah', 'semangat', 'damai', 'sopan', 'rileks', 'pribadi', 'normal', 'awam', 'ajar', 'mubazir', 
    'default', 'otentik', 'payah', 'repot', 'tital', 'aling', 'sama', 'beda', 'liat', 'sendiri', 'khusus',
    'lain', 'anti', 'sedia', 'depan', 'tua', 'natural', 'teliti', 'non', 'bebas', 'dekat', 'dikit',
    'heritage', 'hilang', 'negatif', 'ngaruh', 'lemah', 'kentara', 'positif', 'rata', 'sis', 'total',
    'potent', 'reguler', 'standar', 'rendah', 'full', 'khas'
]
# --- KATA KUNCI FILTER KEMASAN ---
kata_kunci = [
    'kemas', 'kemasan', 'packing', 'packaging', 'paking', 
    'bungkus', 'botol', 'plastik', 'kardus', 'karton', 
    'bubble', 'wrap', 'segel', 'wadah', 'tutup', 'pouch', 'kaleng', 'jar', 'sachet', 'alumunium', 'kedap'
]

# 3. Fungsi Pembersih Template E-Commerce (Kualitas produk: Bagus, dst.)
def bersih_template_ecommerce(teks):
    if pd.isna(teks):
        return ""
    lines = str(teks).split('\n')
    cleaned_lines = []
    # Daftar label template e-commerce yang biasa muncul
    template_labels = [
        'kualitas produk', 'kualitas bahan', 'rasa', 'aroma', 'ketahanan', 'harga', 
        'kapasitas', 'daya larut', 'kegunaan', 'rasakan', 'wewangian', 'bahan', 
        'desain', 'masa kedaluwarsa', 'kualitas', 'pengemasan', 'tipe', 'ukuran', 
        'efektivitas', 'kualitas produk baik'
    ]
    for line in lines:
        line_strip = line.strip()
        # Cari pola label: nilai (misalnya Kualitas produk: Bagus)
        match = re.match(r'^([A-Za-z0-9\s/]+):\s*(.*)$', line_strip)
        if match:
            label = match.group(1).strip().lower()
            value = match.group(2).strip()
            
            # Jika label di sebelah kiri titik dua adalah template e-commerce,
            # atau labelnya sangat pendek (<= 3 kata)
            if label in template_labels or len(label.split()) <= 3:
                # Jika nilainya sangat pendek (<= 2 kata), hapus seluruh baris template
                if len(value.split()) <= 2:
                    continue
                else:
                    # Jika nilainya panjang (review asli yang ditaruh di kolom template),
                    # hilangkan labelnya saja, simpan nilai reviewnya
                    cleaned_lines.append(value)
                    continue
        cleaned_lines.append(line)
    return '\n'.join(cleaned_lines)

# Fungsi Pembersih Teks Lengkap
def membersihkan_teks(teks):
    if pd.isna(teks):
        return ""
    
    # 0. Pembersihan doa / harapan root-level agar tidak menghasilkan false positive 'mudah'
    teks = str(teks)
    teks = re.sub(r'\bmudah\s*-\s*mudahan\b', ' ', teks, flags=re.IGNORECASE)
    teks = re.sub(r'\bmudah2an\b', ' ', teks, flags=re.IGNORECASE)
    teks = re.sub(r'\bsemoga\b', ' ', teks, flags=re.IGNORECASE)
    teks = re.sub(r'\bmoga\b', ' ', teks, flags=re.IGNORECASE)
    
    # 0b. Bersihkan template e-commerce bawaan (Kualitas produk: Bagus, dst.)
    teks = bersih_template_ecommerce(teks)
    
    # a. Menghapus karakter non-alfabet
    teks = re.sub(r'[^a-zA-Z\s]', ' ', teks)
    
    # b. Case folding (huruf kecil)
    teks = teks.lower()
    
    # c. Tokenisasi (Pecah jadi kata)
    kata_kata = teks.split()
    
    # d. NORMALISASI: Mengubah typo menjadi kata baku menggunakan kamus
    kata_normal = [kamus_normalisasi.get(w, w) for w in kata_kata]
    
    # e. Membuang Stopwords (Termasuk kata siluman rasa/pelayanan)
    kata_bersih = [w for w in kata_normal if w not in custom_stopwords]
    
    # f. Stemming (Mengembalikan ke kata dasar menggunakan Sastrawi)
    teks_bersih = stemmer.stem(' '.join(kata_bersih))
    
    return teks_bersih

# 4. Fungsi Ekstraksi Kata Sifat (Kansei) dengan AI Stanza
def ekstrak_kata_sifat(teks):
    if not teks:
        return ""
    doc = nlp(teks)
    kata_sifat = []
    for kalimat in doc.sentences:
        for kata in kalimat.words:
            # Mengambil kata yang dideteksi sebagai ADJ (Adjective/Kata Sifat)
            if kata.upos == 'ADJ':
                kata_sifat.append(kata.lemma)
                
    # a. Context-Aware NLP Filter untuk 'gampang' (menyaring gampang larut/seduh)
    kata_sifat_bersih = []
    kata_kunci_produk = ['larut', 'seduh', 'saji', 'cair', 'aduk', 'sedu', 'minum', 'rasa', 'makan', 'telan']
    for k_sifat in kata_sifat:
        if k_sifat == 'gampang':
            # Cek apakah teks ulasan orisinil (teks) mengandung kata kelarutan/produk
            if any(kp in teks for kp in kata_kunci_produk):
                continue # Dibuang karena mengacu pada kelarutan produk, bukan kemasan
        kata_sifat_bersih.append(k_sifat)
        
    # b. Post-Extraction Stopwords Filter (Pembersih efek samping stemming Sastrawi)
    stopwords_post = {'hijau', 'mudah'}
    kata_sifat_final = [w for w in kata_sifat_bersih if w not in stopwords_post]
    
    # Menggabungkan kembali kata sifat dengan spasi
    return " ".join(kata_sifat_final)

import os

# Fungsi untuk mendeteksi folder output dinamis berikutnya
def get_output_dir(is_first_script=False):
    config_file = 'active_output_dir.txt'
    if is_first_script:
        i = 1
        while True:
            dir_name = f'../output_{i}'
            if not os.path.exists(dir_name):
                break
            if len(os.listdir(dir_name)) == 0:
                break
            i += 1
        with open(config_file, 'w') as f:
            f.write(dir_name)
        return dir_name
    else:
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                return f.read().strip()
        return '../output_1'

# ==================== PROSES UTAMA ====================
file_input_tokopedia = '../data/ulasan_tokopedia.csv'
file_input_shopee = '../data/ulasan_shopee.csv'

output_dir = get_output_dir(is_first_script=True)
file_output = os.path.join(output_dir, 'hasil_kansei_kemasan.csv')
os.makedirs(output_dir, exist_ok=True)

try:
    print(f"\nMembaca data dari Tokopedia: '{file_input_tokopedia}'...")
    df_tokopedia = pd.read_csv(file_input_tokopedia)
    df_tokopedia['Sumber'] = 'Tokopedia'
    print(f"Jumlah ulasan Tokopedia: {len(df_tokopedia)}")

    print(f"Membaca data dari Shopee: '{file_input_shopee}'...")
    df_shopee = pd.read_csv(file_input_shopee)
    df_shopee['Sumber'] = 'Shopee'
    print(f"Jumlah ulasan Shopee: {len(df_shopee)}")

    print("Menggabungkan ulasan Tokopedia & Shopee...")
    df = pd.concat([df_tokopedia[['Ulasan', 'Sumber']], df_shopee[['Ulasan', 'Sumber']]], ignore_index=True)
    print(f"Total ulasan gabungan: {len(df)}")
    
    print("Menyaring ulasan yang khusus membahas kemasan...")
    df_kemasan = df[df['Ulasan'].str.contains('|'.join(kata_kunci), case=False, na=False)].copy()
    print(f"Ditemukan {len(df_kemasan)} ulasan tentang kemasan dari total {len(df)} ulasan.")
    
    print("\n[PROSES 1] Membersihkan Teks, Normalisasi Slang, dan Stemming Sastrawi...")
    df_kemasan['Ulasan_Bersih'] = df_kemasan['Ulasan'].apply(membersihkan_teks)
    
    print("[PROSES 2] Mengekstrak Kata Sifat (Kansei) menggunakan AI Stanza...")
    df_kemasan['Kansei_Words'] = df_kemasan['Ulasan_Bersih'].apply(ekstrak_kata_sifat)
    
    # Membuang baris yang tidak memiliki kata sifat sama sekali setelah diekstrak
    df_final = df_kemasan[df_kemasan['Kansei_Words'].str.strip() != '']
    
    # Menyimpan kolom yang penting saja (Ulasan, Sumber, dan Kansei Word agar aman)
    df_final[['Ulasan', 'Sumber', 'Kansei_Words']].to_csv(file_output, index=False)
    
    print(f"\n[SUKSES] Berhasil mengekstrak Kansei Word dari {len(df_final)} ulasan!")
    print(f"Data telah disimpan ke '{file_output}'.")
    
    print("\nContoh Hasil Ekstraksi:")
    print(df_final[['Ulasan', 'Sumber', 'Kansei_Words']].head(5))

except FileNotFoundError as e:
    print(f"\n[ERROR] File data tidak ditemukan. Pastikan file ulasan sudah lengkap! Detail: {e}")
except Exception as e:
    print(f"\n[ERROR] Terjadi kesalahan: {e}")
