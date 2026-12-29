# Dashboard Peringatan Dini Kelulusan PTN - Student Center
# Prototype rancangan subbab 6.5.1 capstone project. Dijalankan dengan: streamlit run app.py
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Dashboard Peringatan Dini Kelulusan PTN", layout="wide")

T_LOW, T_HIGH = 0.10, 0.70
GROUPS = {
    "Akademik": {
        "Akreditasi": ("Akreditasi sekolah", {0: "A", 1: "B"}),
        "Jurusan": ("Jurusan sekolah", {0: "IPA", 1: "IPS"}),
        "NilaiTO": ("Nilai try out", {1: "Di atas 600", 2: "500–559", 3: "Di bawah 500"}),
        "Ranking": ("Peringkat kelas", {1: "10 besar", 2: "20 besar", 3: "Di atas 20 besar"}),
        "Riwayat": ("Riwayat mengikuti bimbel", {0: "Pernah", 1: "Tidak pernah"}),
    },
    "Non-akademik": {
        "Kehadiran": ("Kehadiran", {1: "Rajin", 2: "Cukup", 3: "Tidak rajin"}),
        "RiwayatOrganisasi": ("Keaktifan organisasi", {0: "Ya", 1: "Tidak"}),
    },
    "Sosial-ekonomi": {
        "PendidikanAyah": ("Pendidikan ayah", {1: "S1", 2: "SMA", 3: "SMP"}),
        "PendidikanIbu": ("Pendidikan ibu", {1: "S1", 2: "SMA", 3: "SMP"}),
        "Penghasilan": ("Penghasilan orang tua", {1: "Di atas 6 juta", 2: "2–6 juta", 3: "Di bawah 2 juta"}),
        "JmlTanggungan": ("Jumlah tanggungan", {i: str(i) for i in range(1, 7)}),
        "StatusBayar": ("Pembayaran bimbel", {0: "Lancar", 1: "Tidak lancar"}),
    },
    "Preferensi PTN": {
        "GradeUniv": ("Pilihan universitas", {0: "Tinggi (QS Asia dan Dunia)", 1: "Sedang (QS Asia)", 2: "Rendah (di luar QS)"}),
        "GradeProdi": ("Pilihan program studi", {0: "Tinggi (peminat ≥30.000)", 1: "Sedang (17.000–<30.000)", 2: "Rendah (<17.000)"}),
        "RasioKeketatan": ("Rasio keketatan", {0: "Tinggi (≥20)", 1: "Sedang (10–<20)", 2: "Rendah (<10)"}),
    },
}
FIT = {c: v for g in GROUPS.values() for c, v in g.items()}
COLS = list(FIT.keys())


@st.cache_resource
def latih_model():
    """Melatih Logistic Regression dari data_latih.csv (2.052 siswa)."""
    d = pd.read_csv("data_latih.csv")
    X, y = d[COLS], d["TargetLolos"]  # TargetLolos: 1 = Belum Lolos, 0 = Lolos
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.10, random_state=42, stratify=y)
    uji = LogisticRegression(max_iter=1000, random_state=42).fit(Xtr, ytr)
    acc = accuracy_score(yte, uji.predict(Xte))
    auc = roc_auc_score(yte, uji.predict_proba(Xte)[:, 1])
    final = LogisticRegression(max_iter=1000, random_state=42).fit(X, y)  # model untuk penilaian
    return final, X.mean(), acc, auc, len(d), len(yte)


def nilai(df, model, rata):
    """Hitung peluang Belum Lolos dan kontribusi tiap faktor."""
    X = df[COLS].astype(float)
    p = model.predict_proba(X)[:, 1]
    kontribusi = (X - rata) * model.coef_[0]
    return p, kontribusi


def kategori(pb):
    return "Rendah" if pb < T_LOW else ("Menengah" if pb < T_HIGH else "Tinggi")


def label(c, v):
    return FIT[c][1].get(int(v), str(v))


def rekomendasi(x, pb):
    r = []
    k = kategori(pb)
    if k == "Tinggi":
        r.append("**Prioritas:** Masukkan ke daftar pembinaan prioritas pada periode try out berikutnya.")
    elif k == "Menengah":
        r.append("**Prioritas:** Pantau setiap periode try out dan kuatkan faktor yang masih lemah; siswa ini masih berpeluang diselamatkan.")
    else:
        r.append("**Prioritas:** Pertahankan pembinaan reguler dan pantau secara berkala.")
    if x["Ranking"] >= 2 or x["NilaiTO"] >= 2:
        r.append("**Strategi 1:** Pembinaan akademik berbasis peringkat dan nilai try out: tutor tambahan pada materi dengan skor terendah.")
    if x["Kehadiran"] >= 2:
        r.append("**Strategi 2:** Penguatan kehadiran dan kedisiplinan: hubungi siswa dan orang tua bila kehadiran menurun.")
    if x["Akreditasi"] == 1:
        r.append("**Strategi 3:** Pendampingan siswa dari sekolah berakreditasi lebih rendah, karena kuota SNBP sekolah ini lebih kecil.")
    sulit = sum([x["GradeUniv"] == 0, x["GradeProdi"] == 0, x["RasioKeketatan"] == 0])
    s5 = (f"**Strategi 5:** Konsultasi pilihan PTN: universitas {label('GradeUniv', x['GradeUniv'])}, "
          f"program studi {label('GradeProdi', x['GradeProdi'])}, rasio keketatan {label('RasioKeketatan', x['RasioKeketatan'])}.")
    if sulit >= 2 and pb >= T_LOW:
        s5 += " Pertimbangkan pilihan cadangan dengan keketatan lebih rendah."
    r.append(s5)
    return r


def tampil_hasil(x, model, rata):
    p, kon = nilai(pd.DataFrame([x]), model, rata)
    pb = float(p[0])
    c1, c2, c3 = st.columns(3)
    c1.metric("Peluang Lolos PTN", f"{(1 - pb) * 100:.1f}%".replace(".", ","))
    c2.metric("Prediksi", "Belum Lolos" if pb >= 0.5 else "Lolos")
    c3.metric("Tingkat risiko", kategori(pb))
    st.progress(min(max(pb, 0.0), 1.0), text=f"Peluang Belum Lolos {pb * 100:.1f}%".replace(".", ","))
    st.markdown("##### Faktor dominan siswa ini")
    top = kon.iloc[0].reindex(kon.iloc[0].abs().sort_values(ascending=False).index)[:6]
    tabel = pd.DataFrame({
        "Faktor": [FIT[c][0] for c in top.index],
        "Kondisi siswa": [label(c, x[c]) for c in top.index],
        "Pengaruh": top.values.round(2),
        "Arah": ["menaikkan risiko Belum Lolos" if v > 0 else "menurunkan risiko" for v in top.values],
    })
    st.dataframe(tabel, hide_index=True, column_config={"Faktor": st.column_config.TextColumn("Faktor", width=170), "Kondisi siswa": st.column_config.TextColumn("Kondisi siswa", width=230), "Pengaruh": st.column_config.NumberColumn("Pengaruh", width=80), "Arah": st.column_config.TextColumn("Arah", width=260)})
    st.bar_chart(pd.Series(top.values, index=[FIT[c][0] for c in top.index]))
    st.markdown("##### Rekomendasi pembinaan")
    for baris in rekomendasi(x, pb):
        st.markdown("- " + baris)


model, rata, akurasi, auc, n_data, n_uji = latih_model()

st.title("Dashboard Peringatan Dini Kelulusan PTN")
st.caption("Alat bantu keputusan untuk Manajer Akademik Student Center. Prediksi adalah bahan pertimbangan, bukan keputusan akhir.")

with st.sidebar:
    st.header("Unggah data siswa")
    st.write("Berkas CSV atau Excel dengan 15 kolom prediktor. Kolom Kode, Kelas, dan Cabang bersifat opsional.")
    berkas = st.file_uploader("Pilih berkas", type=["csv", "xlsx"])
    st.divider()
    st.write(f"**Model:** Logistic Regression  \n**Akurasi:** {akurasi * 100:.2f}%  \n**AUC:** {auc:.4f}".replace(".", ","))
    st.caption(f"Dilatih dari {n_data:,} siswa 2021–2025; diuji pada {n_uji} siswa (90:10).".replace(",", "."))

if berkas is not None:
    data = pd.read_csv(berkas) if berkas.name.lower().endswith(".csv") else pd.read_excel(berkas)
else:
    data = pd.read_csv("contoh_unggah.csv")
    st.info("Menampilkan data contoh. Unggah berkas Anda di panel kiri untuk menggantinya.")

kurang = [c for c in COLS if c not in data.columns]
if kurang:
    st.error("Kolom berikut belum ada di berkas: " + ", ".join(kurang))
    st.stop()
kosong = data[COLS].isna().any(axis=1)
if kosong.any():
    st.warning(f"{int(kosong.sum())} baris punya sel kosong dan dilewati.")
    data = data[~kosong].copy()
data = data.reset_index(drop=True)
for opsi in ["Kode", "Kelas", "Cabang"]:
    if opsi not in data.columns:
        data[opsi] = "-" if opsi != "Kode" else [f"S-{i + 1:03d}" for i in range(len(data))]

p, kon = nilai(data, model, rata)
data["PeluangLolos"] = 1 - p
data["Risiko"] = [kategori(v) for v in p]

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Ringkasan", "Daftar siswa", "Detail siswa", "Simulasi", "Rumus Model"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah siswa", len(data))
    for kol, k in zip((c2, c3, c4), ("Tinggi", "Menengah", "Rendah")):
        kol.metric(f"Risiko {k.lower()}", int((data["Risiko"] == k).sum()))
    st.markdown("##### Sebaran risiko per cabang")
    pivot = pd.crosstab(data["Cabang"], data["Risiko"]).reindex(columns=["Tinggi", "Menengah", "Rendah"], fill_value=0)
    st.bar_chart(pivot, color=["#d64545", "#e8a33d", "#3b9c6b"])
    st.caption("Risiko tinggi: peluang Belum Lolos ≥70%; menengah: 10% sampai <70%; rendah: <10%.")

with tab2:
    f1, f2 = st.columns(2)
    cabang = f1.multiselect("Cabang", sorted(data["Cabang"].astype(str).unique()))
    risiko = f2.multiselect("Tingkat risiko", ["Tinggi", "Menengah", "Rendah"], default=["Tinggi", "Menengah"])
    v = data.copy()
    if cabang:
        v = v[v["Cabang"].astype(str).isin(cabang)]
    if risiko:
        v = v[v["Risiko"].isin(risiko)]
    v = v.sort_values("PeluangLolos")
    tampil = v[["Kode", "Kelas", "Cabang", "PeluangLolos", "Risiko"]].rename(columns={"PeluangLolos": "Peluang Lolos (%)"})
    tampil["Peluang Lolos (%)"] = (tampil["Peluang Lolos (%)"] * 100).round(1)
    st.dataframe(tampil, hide_index=True, height=min(35 * (len(tampil) + 1) + 2, 1500),
                 column_config={"Peluang Lolos (%)": st.column_config.ProgressColumn("Peluang Lolos (%)", min_value=0, max_value=100, format="%.1f")})
    st.download_button("Unduh daftar (CSV)", tampil.to_csv(index=False).encode("utf-8"), "daftar_risiko_siswa.csv", "text/csv")

with tab3:
    kode = st.selectbox("Pilih siswa", data["Kode"].tolist())
    baris = data[data["Kode"] == kode].iloc[0]
    st.write(f"**{kode}** | Kelas {baris['Kelas']} | Cabang {baris['Cabang']}")
    tampil_hasil({c: baris[c] for c in COLS}, model, rata)

with tab4:
    st.write("Ubah kondisi siswa untuk melihat dampaknya terhadap peluang Lolos.")
    x = {}
    for grup, fitur in GROUPS.items():
        st.markdown(f"**{grup}**")
        kolom = st.columns(len(fitur))
        for kol, (c, (nama, opsi)) in zip(kolom, fitur.items()):
            pilihan = kol.selectbox(nama, list(opsi.keys()), format_func=lambda k, o=opsi: o[k], key="sim_" + c)
            x[c] = pilihan
    st.divider()
    tampil_hasil(x, model, rata)

with tab5:
    st.markdown("##### 1. Rumus Logistic Regression")
    st.write("Model menjumlahkan 15 variabel prediktor yang masing-masing dikalikan koefisiennya, lalu mengubah hasilnya menjadi peluang.")
    st.latex(r"z = b + \beta_1 x_1 + \beta_2 x_2 + \cdots + \beta_{15} x_{15}")
    st.latex(r"P(\text{Belum Lolos}) = \frac{1}{1 + e^{-z}} \qquad P(\text{Lolos}) = 1 - P(\text{Belum Lolos})")
    st.caption("b = konstanta (intercept); β = koefisien tiap variabel; x = nilai kode jawaban siswa pada variabel itu. "
               "Koefisien positif menaikkan peluang Belum Lolos, koefisien negatif menurunkannya.")

    st.markdown("##### 2. Aturan tingkat risiko")
    st.latex(r"P < 10\% \Rightarrow \text{Rendah} \qquad 10\% \le P < 70\% \Rightarrow \text{Menengah} \qquad P \ge 70\% \Rightarrow \text{Tinggi}")

    st.markdown("##### 3. Koefisien model (hasil pelatihan pada data Student Center)")
    koef = pd.DataFrame({
        "Variabel": ["Konstanta (b)"] + [FIT[c][0] for c in COLS],
        "Kolom": ["-"] + COLS,
        "Koefisien": [float(model.intercept_[0])] + [float(v) for v in model.coef_[0]],
    })
    koef["Arah"] = ["-"] + ["menaikkan risiko Belum Lolos" if v > 0 else "menurunkan risiko Belum Lolos" for v in model.coef_[0]]
    koef["Koefisien"] = koef["Koefisien"].round(4)
    st.dataframe(koef, hide_index=True, height=35 * (len(koef) + 1) + 2)
    ak = f"{akurasi * 100:.2f}".replace(".", ",")
    st.caption(f"Model dilatih dari {f'{n_data:,}'.replace(',', '.')} siswa 2021–2025. Akurasi {ak}% dan AUC {f'{auc:.4f}'.replace('.', ',')} dihitung pada {n_uji} siswa uji (pembagian 90:10).")

    st.markdown("##### 4. Contoh perhitungan untuk satu siswa")
    kode_h = st.selectbox("Pilih siswa", data["Kode"].tolist(), key="rumus_siswa")
    br = data[data["Kode"] == kode_h].iloc[0]
    xs = np.array([float(br[c]) for c in COLS])
    bagian = xs * model.coef_[0]
    z = float(model.intercept_[0] + bagian.sum())
    pb_h = 1 / (1 + np.exp(-z))
    hit = pd.DataFrame({
        "Variabel": [FIT[c][0] for c in COLS],
        "Kondisi siswa": [label(c, br[c]) for c in COLS],
        "Nilai kode (x)": xs,
        "Koefisien (β)": model.coef_[0].round(4),
        "β × x": bagian.round(4),
    })
    st.dataframe(hit, hide_index=True, height=35 * (len(hit) + 1) + 2,
                 column_config={"Variabel": st.column_config.TextColumn("Variabel", width=190), "Kondisi siswa": st.column_config.TextColumn("Kondisi siswa", width=270)})
    fmt = lambda v: f"{v:.4f}".replace(".", "{,}")
    st.latex(rf"z = {fmt(float(model.intercept_[0]))} + ({fmt(float(bagian.sum()))}) = {fmt(z)}")
    pct = lambda v: f"{v * 100:.2f}".replace(".", "{,}")
    st.latex(rf"P(\text{{Belum Lolos}}) = \frac{{1}}{{1 + e^{{-({fmt(z)})}}}} = {pct(pb_h)}\% \qquad P(\text{{Lolos}}) = {pct(1 - pb_h)}\%")
    st.caption(f"Tingkat risiko siswa ini: {kategori(pb_h)}.")

    st.markdown("##### 5. Kode Python inti")
    st.code("""from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# TargetLolos: 1 = Belum Lolos, 0 = Lolos
X, y = data[COLS], data["TargetLolos"]
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.10, random_state=42, stratify=y)

# Model uji: untuk menghitung akurasi dan AUC
uji = LogisticRegression(max_iter=1000, random_state=42).fit(Xtr, ytr)

# Model dashboard: dilatih dengan seluruh data
model = LogisticRegression(max_iter=1000, random_state=42).fit(X, y)

# Peluang Belum Lolos: P = 1 / (1 + exp(-z)), z = b + jumlah(koef * x)
p = model.predict_proba(X_baru)[:, 1]

# Tingkat risiko
def kategori(p):
    return "Rendah" if p < 0.10 else ("Menengah" if p < 0.70 else "Tinggi")

# Kontribusi tiap faktor = koefisien * (nilai siswa - rata-rata data latih)
kontribusi = (X_baru - X.mean()) * model.coef_[0]
""", language="python")

st.caption("Prototype rancangan subbab 6.5.1 capstone project Student Center. Dashboard belum diuji coba di lapangan.")
