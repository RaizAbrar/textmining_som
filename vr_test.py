import pandas as pd
import numpy as np
from scipy.stats import pearsonr

# 1. Load data
file_name = 'Kuesioner Evaluasi Konsep Desain Terhadap Kemasan Matcha Bubuk  (Responses).csv'
df = pd.read_csv(file_name, sep=';')

# 2. Fix typo
df.rename(columns={'MInimalis2': 'Minimalis 26', 'MInimalis 27': 'Minimalis 27'}, inplace=True)
concepts = ['Ergonomi', 'Atraktif', 'Tangguh', 'Premium', 'Minimalis']

# Memastikan data lengkap (30 responden penuh)
all_concept_cols = []
for c in concepts:
    cols = [f"{c} {s}" if s > 1 else c for s in range(1, 31)]
    all_concept_cols.extend(cols)

df[all_concept_cols] = df[all_concept_cols].apply(pd.to_numeric, errors='coerce')
df_valid = df.dropna(subset=all_concept_cols).copy()

# 3. Restrukturisasi Data (Unstacking / Melt)
# Mengubah 30 responden menjadi 900 baris observasi
restructured_data = []

for idx, row in df_valid.iterrows():
    for s in range(1, 31):
        sample_scores = {}
        for c in concepts:
            col_name = f"{c} {s}" if s > 1 else c
            sample_scores[c] = row[col_name]
        restructured_data.append(sample_scores)

df_reshaped = pd.DataFrame(restructured_data)

# 4. Hitung Skor Total per observasi
df_reshaped['Skor_Total'] = df_reshaped.sum(axis=1)

# 5. UJI VALIDITAS (Pearson)
print("=== HASIL UJI VALIDITAS (N=900) ===")
r_tabel = 0.065

for c in concepts:
    r_hitung, p_val = pearsonr(df_reshaped[c], df_reshaped['Skor_Total'])
    status = "VALID" if r_hitung > r_tabel else "TIDAK VALID"
    print(f"{c: <12}: r-hitung = {r_hitung:.3f} | {status}")

# 6. UJI RELIABILITAS (Cronbach's Alpha)
print("\n=== HASIL UJI RELIABILITAS (N=900) ===")
k = len(concepts)
item_variances = df_reshaped[concepts].var(ddof=1).sum()
total_variance = df_reshaped['Skor_Total'].var(ddof=1)
alpha = (k / (k - 1)) * (1 - (item_variances / total_variance))
status_alpha = "RELIABEL" if alpha > 0.60 else "TIDAK RELIABEL"
print(f"Cronbach's Alpha = {alpha:.3f} | {status_alpha}")