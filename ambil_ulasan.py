import time
import random
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from selenium.webdriver.common.action_chains import ActionChains

print("=== SCRIPT 2: EKSTRAKSI ULASAN (VERSI SMART SCROLL) ===")

try:
    df_links = pd.read_csv('../data/link_toko.csv')
    links_to_scrape = df_links['Link_Toko'].tolist()
    print(f"Berhasil memuat {len(links_to_scrape)} link dari file '../data/link_toko.csv'.")
except Exception as e:
    print("Gagal membaca '../data/link_toko.csv'. Pastikan Script 1 sudah dijalankan!")
    exit()

options = webdriver.ChromeOptions()
options.add_argument('--disable-blink-features=AutomationControlled')
options.add_experimental_option('excludeSwitches', ['enable-logging'])
driver = webdriver.Chrome(options=options)

all_reviews = []

# Membuka 5 toko pertama (Ubah angka 5 jika ingin mengambil semua toko)
for index, link in enumerate(links_to_scrape[:235]):
    print(f"\n==================================================")
    print(f"[Toko {index + 1}] Membuka URL: {link[:80]}...")
    
    driver.get(link)
    
    waktu_tunggu = random.uniform(7.0, 10.0)
    print(f"  -> Menunggu loading awal {waktu_tunggu:.1f} detik...")
    time.sleep(waktu_tunggu)

    print("  -> Memulai Smart Scroll...")
    ulasan_ditemukan = False
    
    # PERBAIKAN UTAMA: Gulir pelan, berhenti kalau ulasan ketemu!
    for i in range(25): 
        driver.execute_script("window.scrollBy(0, 350);") # Jarak scroll diperpendek
        time.sleep(1.2)
        
        # Mengecek apakah elemen ulasan sudah terlihat di layar
        cek_ulasan = driver.find_elements(By.CSS_SELECTOR, "[data-testid='lblItemUlasan']")
        if len(cek_ulasan) > 0:
            print(f"  -> BINGO! Area ulasan tertangkap pada scroll ke-{i+1}. Mengerem bot!")
            ulasan_ditemukan = True
            time.sleep(2) # Beri napas sebentar agar ulasan termuat sempurna
            break # Hentikan proses scroll agar tidak kebablasan ke bawah
            
    if not ulasan_ditemukan:
        print("  -> Ulasan tidak muncul setelah dicari. Kemungkinan toko kosong. SKIP!")
        continue # Langsung lompat ke toko berikutnya

    page_number = 1

    while True:
        try:
            print(f"  -> Mengambil Halaman {page_number}...")

            review_elements = WebDriverWait(driver, 5).until(
                EC.presence_of_all_elements_located((By.CSS_SELECTOR, "[data-testid='lblItemUlasan']"))
            )

            # 1. BUKA TOMBOL SELENGKAPNYA (HANYA SEKALI)
            buttons = driver.find_elements(By.CSS_SELECTOR, "button.css-89c2tx")
            for btn in buttons:
                try:
                    if "Selengkapnya" in btn.text:
                        driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", btn)
                        time.sleep(0.5)
                        driver.execute_script("arguments[0].click();", btn)
                except:
                    continue
            
            time.sleep(1) # Beri jeda agar teks terbuka sempurna

            # 2. EKSTRAKSI TEKS (HANYA SATU KALI LOOP)
            ulasan_baru = 0
            for element in review_elements:
                try:
                    text = driver.execute_script("return arguments[0].textContent;", element).strip()
                    
                    if text.endswith("Selengkapnya"):
                        text = text[:-12].strip()
                    
                    if text and text not in all_reviews:
                        all_reviews.append(text)
                        ulasan_baru += 1
                except Exception:
                    continue

            print(f"     Berhasil menarik {ulasan_baru} ulasan baru. (Total CSV sementara: {len(all_reviews)})")
            
            # Jika halaman 1 benar-benar kosong, baru skip
            if ulasan_baru == 0 and page_number == 1:
                print("  -> Sepertinya ini ulasan nyasar atau kosong. SKIP ke Toko Berikutnya.")
                break

            # 3. CARI & KLIK TOMBOL NEXT (VERSI SUPER STABIL)
            try:
                wait = WebDriverWait(driver, 10)
                next_button = wait.until(EC.element_to_be_clickable(
                    (By.CSS_SELECTOR, "nav[data-unify='Pagination'] button[aria-label='Laman berikutnya']")
                ))

                is_disabled = next_button.get_attribute("disabled")
                if is_disabled is not None:
                    print("  -> Tombol Next sudah tidak aktif (Halaman Terakhir).")
                    break

                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", next_button)
                time.sleep(1.5)
                driver.execute_script("arguments[0].click();", next_button)
                
                print(f"  -> Berhasil klik Next! Pindah ke Halaman {page_number + 1}")
                time.sleep(random.uniform(4.0, 6.0)) 
                page_number += 1

            except (TimeoutException, NoSuchElementException):
                print("  -> Tombol Next tidak terdeteksi atau ulasan habis. Pindah ke toko lain.")
                break

        except TimeoutException:
            print("  -> Timeout saat mencari elemen ulasan. SKIP!")
            break

driver.quit()

if all_reviews:
    df_hasil = pd.DataFrame(all_reviews, columns=['Ulasan'])
    df_hasil.to_csv('../output/ulasan_lengkap.csv', index=False, encoding='utf-8')
    print(f"\n[SELESAI BESAR] {len(all_reviews)} total ulasan berhasil disimpan ke '../output/ulasan_lengkap.csv'")
else:
    print("\n[GAGAL] Tidak ada data ulasan yang tersimpan.")
