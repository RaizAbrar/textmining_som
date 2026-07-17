import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
import urllib.parse

print("=== SCRIPT 1: PENGUMPUL LINK MULTI-KEYWORD ===")

options = webdriver.ChromeOptions()
options.page_load_strategy = 'eager' # Mempercepat loading layar
options.add_argument('--disable-blink-features=AutomationControlled')
options.add_experimental_option('excludeSwitches', ['enable-logging'])
driver = webdriver.Chrome(options=options)

# --- DAFTAR KATA KUNCI PENCARIAN ---
daftar_keyword = [
    "matcha bubuk",
    "pure matcha",
    "matcha powder",
    "matcha murni",
    "uji matcha",
    "ceremonial matcha"
]

# --- DAFTAR KATA TERLARANG (FILTER NEGATIF) ---
kata_terlarang = [
    'chocolatos', 'coklat', 'cokelat', 'latte', 'minuman-serbuk', 
    'sachet', 'renceng', 'masker', 'skincare', 'lulur', 'sabun', 'facial', 'lip',
    'minuman', 'drink', 'bubble', 'boba', 'frappe', 'blend', 'kiloan', '1kg', 'rasa', 'flavour', 'cafe',
    'whisk', 'chasen', 'bambu', 'brush', 'pengaduk', 'sendok',
    'vanilla', 'taro', 'red-velvet', 'blue-tea'
]

product_links = []
link_terbuang = 0
total_duplikat = 0

try:
    # Bot akan memproses setiap kata kunci satu per satu
    for keyword in daftar_keyword:
        print(f"\n>>> [MENCARI KEYWORD]: '{keyword}' <<<")
        
        # Mengubah spasi menjadi %20 untuk URL Tokopedia
        keyword_url = urllib.parse.quote(keyword)
        search_url = f"https://www.tokopedia.com/search?ob=5&srp_component_id=04.06.00.00&q={keyword_url}"
        
        driver.get(search_url)
        print("Menunggu halaman dimuat (Selesaikan Captcha jika muncul!)...")
        time.sleep(8)

        print("Menggulir halaman...")
        for _ in range(8):
            driver.execute_script("window.scrollBy(0, 600);")
            time.sleep(1.5)

        cards = driver.find_elements(By.CSS_SELECTOR, "div.css-5wh65g a[data-theme='default']")
        print(f"Menemukan {len(cards)} produk di halaman ini. Mulai menyaring...")
        
        for card in cards:
            href = card.get_attribute('href')
            
            if href and "tokopedia.com/" in href:
                # --- FITUR BARU: POTONG BUNTUT TRACKING TOKOPEDIA ---
                # Mengambil URL murni saja (membuang semua tulisan setelah tanda '?')
                clean_url = href.split('?')[0]
                
                # 1. Cek Duplikat Lintas Keyword (Pakai URL Bersih)
                if clean_url in product_links:
                    total_duplikat += 1
                    continue # Lewati jika sudah ada di keranjang
                
                href_lower = clean_url.lower()
                
                # 2. Cek Filter Negatif (Penyusup)
                mengandung_terlarang = any(kata in href_lower for kata in kata_terlarang)
                if mengandung_terlarang:
                    link_terbuang += 1
                else:
                    # PASTIKAN MENYIMPAN URL YANG SUDAH BERSIH DARI BUNTUT
                    product_links.append(clean_url)
                    
        print(f"Total Link Bersih Sementara: {len(product_links)}")
        time.sleep(3) # Jeda nafas agar tidak dicurigai sistem Tokopedia
            
    print("\n==================================================")
    print(f"BINGO! Selesai menyisir {len(daftar_keyword)} kata kunci.")
    print(f"-> Total Link Bersih Didapat : {len(product_links)}")
    print(f"-> Total Penyusup Dibuang    : {link_terbuang}")
    print(f"-> Total Duplikat Dicegah    : {total_duplikat} (Produk yang muncul di >1 keyword)")
    print("==================================================")
    
except Exception as e:
    print("Gagal mengambil link:", e)

finally:
    driver.quit()

# Menyimpan hasil akhir
if product_links:
    df = pd.DataFrame(product_links, columns=['Link_Toko'])
    df.to_csv('link_toko_bersih.csv', index=False)
    print("\n[SELESAI] Data link bersih berhasil disimpan di 'link_toko_bersih.csv'")
else:
    print("\n[GAGAL] Tidak ada link bersih yang ditemukan.")