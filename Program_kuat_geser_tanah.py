"""
PROGRAM ANALISIS PARAMETER KUAT GESER TANAH
Uji geser langsung (c dan phi) dan uji tekan bebas (qu, cu, konsistensi)

Rumus dan urutan perhitungan sama dengan program terminal
(program_kuat_geser_tanah.py) dan algoritma pada laporan.

Cara menjalankan:
    pip install streamlit pandas numpy
    streamlit run Program_kuat_geser_tanah.py
"""

import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Tampil di bagian bawah halaman.
NAMA_PEMBUAT = ("Jeshua Christian Putra Pranolo & Satria Wisnu Wicaksana - "
                "Algoritma Pemrograman Komputer, Teknik Sipil")

# Data contoh (Sampel A dan B pada Bab 4 laporan), dipakai sebagai isian awal.
SAMPEL_A = [("180", "160"), ("360", "259"), ("540", "367")]
SAMPEL_B = [("0", "0"), ("1", "66"), ("2", "102"),
            ("3", "121"), ("4", "128"), ("5", "123")]

# Tabel 2.1: batas atas qu (kN/m2) dan nama konsistensinya
TABEL_KONSISTENSI = [
    (25, "Sangat lunak", "0 - 25"),
    (50, "Lunak", "25 - 50"),
    (100, "Sedang", "50 - 100"),
    (200, "Kaku", "100 - 200"),
    (400, "Sangat kaku", "200 - 400"),
    (math.inf, "Keras", "> 400"),
]


# ======================================================================
# FUNGSI BANTU
# ======================================================================
def fmt(x, desimal=2):
    """Angka -> teks dengan koma desimal, misalnya 15.278 -> '15,28'."""
    return f"{x:.{desimal}f}".replace(".", ",")


def fmt_ribuan(x, desimal=2):
    """Seperti fmt, dengan spasi sebagai pemisah ribuan."""
    return f"{x:,.{desimal}f}".replace(",", " ").replace(".", ",")


def ke_angka(teks):
    """Ubah masukan menjadi float; bukan angka -> None.
    Titik dan koma sama-sama diterima sebagai pemisah desimal."""
    teks = teks.strip().replace(",", ".")
    if not teks or any(c not in "0123456789+-.eE" for c in teks):
        return None
    try:
        nilai = float(teks)
    except ValueError:
        return None
    return nilai if math.isfinite(nilai) else None


def input_angka(label, key, default, tolak, pesan, bantuan=None, wadah=None):
    """Kolom isian angka. Mengembalikan float, atau None bila tidak valid
    (pesan kesalahan ditampilkan di bawah kolom)."""
    w = wadah if wadah is not None else st
    teks = w.text_input(label, value=default, key=key, help=bantuan)
    nilai = ke_angka(teks)
    if nilai is None or tolak(nilai):
        w.error(pesan)
        return None
    return nilai


# ======================================================================
# FUNGSI KONSISTENSI (Tabel 2.1)
# ======================================================================
def konsistensi(qu):
    """Menentukan konsistensi tanah lempung dari qu (kN/m2)."""
    if qu < 25:
        return "Sangat lunak"
    elif qu < 50:
        return "Lunak"
    elif qu < 100:
        return "Sedang"
    elif qu < 200:
        return "Kaku"
    elif qu < 400:
        return "Sangat kaku"
    else:
        return "Keras"


# ======================================================================
# PERHITUNGAN UJI GESER LANGSUNG
# ======================================================================
def hitung_geser(A_cm2, daftar_N, daftar_T):
    """Mengembalikan dict hasil, atau None bila regresi tidak bisa dibuat."""
    n = len(daftar_N)
    A = A_cm2 * 0.0001                       # cm2 -> m2

    sigma, tau = [], []
    # nilai awal untuk penjumlahan regresi
    sum_sigma = sum_tau = sum_sigma2 = sum_sigma_tau = 0.0
    # hitung tegangan setiap benda uji dan jumlahkan untuk regresi
    for N, T in zip(daftar_N, daftar_T):
        s = N / A / 1000                     # sigma = N / A (kN/m2)
        t = T / A / 1000                     #         tau   = T / A
        sigma.append(s)
        tau.append(t)
        sum_sigma += s
        sum_tau += t
        sum_sigma2 += s ** 2
        sum_sigma_tau += s * t

    # pembagi regresi
    S = n * sum_sigma2 - sum_sigma ** 2
    # bila semua gaya normal sama, garis tidak bisa dibuat
    if abs(S) < 1e-9 * n * sum_sigma2:
        return None

    # regresi linear tau = a + b * sigma, lalu kohesi dan sudut geser dalam
    b = (n * sum_sigma_tau - sum_sigma * sum_tau) / S
    a = (sum_tau - b * sum_sigma) / n
    c = a
    phi = float(np.degrees(np.arctan(b)))
    return {"n": n, "A": A, "sigma": sigma, "tau": tau,
            "sum_sigma": sum_sigma, "sum_tau": sum_tau,
            "sum_sigma2": sum_sigma2, "sum_sigma_tau": sum_sigma_tau,
            "S": S, "b": b, "a": a, "c": c, "phi": phi}


# ======================================================================
# PERHITUNGAN UJI TEKAN BEBAS
# ======================================================================
def hitung_tekan(D, L0_cm, daftar_dL, daftar_P):
    L0 = L0_cm * 10                          # cm -> mm
    A0 = np.pi * D ** 2 / 4                  #         luas awal (cm2)

    qu = 0.0                                 # tegangan terbesar sementara
    idx_maks = 0
    eps_list, A_list, sigma_list = [], [], []
    for i, (dL, P) in enumerate(zip(daftar_dL, daftar_P)):
        eps = dL / L0                        # regangan
        A = A0 / (1 - eps)                   #         luas terkoreksi (cm2)
        sigma = 10 * P / A                   #         1 N/cm2 = 10 kN/m2
        eps_list.append(eps)
        A_list.append(A)
        sigma_list.append(sigma)
        if sigma > qu:                       # simpan tegangan terbesar
            qu = sigma
            idx_maks = i

    cu = qu / 2
    # konsistensi ditentukan dari qu
    return {"A0": A0, "L0": L0, "eps": eps_list, "A": A_list,
            "sigma": sigma_list, "qu": qu, "cu": cu,
            "idx_maks": idx_maks, "jenis": konsistensi(qu)}


# ======================================================================
# KESIMPULAN HASIL AKHIR
# ======================================================================
def keterangan_geser(c, phi):
    """Kalimat kesimpulan uji geser langsung."""
    return [
        "Dari grafik hubungan antara tegangan normal (σ) dan tegangan "
        f"geser (τ) didapatkan persamaan garis keruntuhan τ = {fmt(c)} + "
        f"σ tan {fmt(phi)}°. Diperoleh nilai kohesi (c) sebesar "
        f"{fmt(c)} kN/m² dan sudut geser dalam (φ) sebesar {fmt(phi)}°."
    ]


def keterangan_tekan(qu, cu, jenis):
    """Kalimat kesimpulan uji tekan bebas."""
    return [
        "Berdasarkan hasil perhitungan, didapatkan kuat tekan bebas (qu) "
        f"sebesar {fmt(qu)} kN/m² dan kohesi tak terdrainase (cu) sebesar "
        f"{fmt(cu)} kN/m². Berdasarkan Tabel 2.1, tanah termasuk dalam "
        f"konsistensi {jenis.lower()}."
    ]


# ======================================================================
# TAB PANDUAN
# ======================================================================
def tab_panduan():
    st.subheader("Tentang program ini")
    st.write(
        "Program ini mengolah data uji laboratorium mekanika tanah menjadi "
        "parameter kuat geser tanah. Ada dua uji yang bisa diolah: uji geser "
        "langsung (menghasilkan kohesi c dan sudut geser dalam φ) dan uji "
        "tekan bebas (menghasilkan kuat tekan bebas qu, kohesi tak "
        "terdrainase cu, dan konsistensi tanah lempung)."
    )

    st.subheader("Cara memakai")
    st.markdown(
        "1. Pilih tab sesuai uji yang datanya ingin diolah.\n"
        "2. Isi data pada kolom yang tersedia. Isian awal adalah data contoh "
        "(Sampel A dan Sampel B pada laporan), jadi hasilnya langsung muncul "
        "dan bisa dibandingkan dengan perhitungan manual.\n"
        "3. Ganti isian dengan data uji Anda. Hasil berubah otomatis, tidak "
        "ada tombol hitung.\n"
        "4. Bila ada isian yang tidak valid, pesan kesalahan muncul di bawah "
        "kolomnya dan hasil belum ditampilkan.\n\n"
        "Angka desimal boleh ditulis dengan koma (3,8) maupun titik (3.8)."
    )

    st.subheader("Satuan yang dipakai")
    st.markdown(
        "- Luas bidang geser A: cm²\n"
        "- Gaya normal N, gaya geser puncak T, dan beban aksial P: N "
        "(newton)\n"
        "- Diameter D dan tinggi awal L0 benda uji: cm\n"
        "- Deformasi aksial ΔL: mm\n"
        "- Semua tegangan dan hasil (σ, τ, c, qu, cu): kN/m²"
    )

    st.subheader("Rumus uji geser langsung")
    st.latex(r"\sigma = \frac{N}{A} \qquad \tau = \frac{T}{A}")
    st.latex(r"\tau = a + b\,\sigma")
    st.latex(r"b = \frac{n\sum \sigma\tau - \sum\sigma \sum\tau}"
             r"{n\sum \sigma^2 - \left(\sum\sigma\right)^2} \qquad "
             r"a = \frac{\sum\tau - b\sum\sigma}{n}")
    st.latex(r"c = a \qquad \varphi = \arctan(b)")
    st.write(
        "Setiap benda uji menghasilkan satu titik (σ, τ). Garis lurus "
        "terbaik melalui titik-titik itu dicari dengan regresi linear metode "
        "kuadrat terkecil. Perpotongan garis dengan sumbu τ adalah kohesi c, "
        "dan kemiringannya menentukan sudut geser dalam φ. Dibutuhkan "
        "minimal 3 benda uji dengan gaya normal yang berbeda-beda."
    )

    st.subheader("Rumus uji tekan bebas")
    st.latex(r"\varepsilon = \frac{\Delta L}{L_0} \qquad "
             r"A = \frac{A_0}{1-\varepsilon} \qquad "
             r"\sigma = \frac{P}{A}")
    st.latex(r"q_u = \sigma_{\text{terbesar}} \qquad c_u = \frac{q_u}{2}")
    st.write(
        "Selama dibebani, benda uji memendek dan menggembung sehingga luas "
        "penampangnya bertambah. Karena itu luas dikoreksi dengan A = "
        "A0 / (1 − ε) sebelum tegangan dihitung. Kuat tekan bebas qu adalah "
        "tegangan aksial terbesar dari seluruh pembacaan."
    )

    st.subheader("Konsistensi tanah lempung (Tabel 2.1)")
    st.dataframe(
        pd.DataFrame([{"Konsistensi": nama, "qu (kN/m²)": rentang}
                      for _, nama, rentang in TABEL_KONSISTENSI]),
        hide_index=True)
    st.caption("Batas bawah termasuk dalam kelasnya, misalnya qu = 100 "
               "kN/m² tergolong kaku.")

    st.subheader("Catatan")
    st.markdown(
        "- Uji geser langsung dan uji tekan bebas masing-masing memakai "
        "data benda uji yang berbeda, jadi hasilnya tidak saling "
        "menggantikan.\n"
        "- Uji tekan bebas hanya cocok untuk tanah lempung jenuh yang "
        "kohesif.\n"
        "- Hasil berupa perhitungan dari data yang dimasukkan, bukan "
        "pengganti analisis geoteknik yang lengkap."
    )


# ======================================================================
# TAB UJI GESER LANGSUNG
# ======================================================================
def tab_geser():
    st.subheader("Uji geser langsung: kohesi c dan sudut geser dalam φ")
    st.write("Isi luas bidang geser dan jumlah benda uji, lalu isi gaya "
             "normal N dan gaya geser puncak T untuk setiap benda uji.")

    c1, c2 = st.columns(2)
    A_cm2 = input_angka("Luas bidang geser A (cm²)", "g_A", "36",
                        lambda v: v <= 0, "A harus lebih besar dari 0",
                        "Contoh: kotak geser 6 cm x 6 cm, A = 36 cm².",
                        wadah=c1)
    n = c2.number_input("Jumlah benda uji n (minimal 3)", min_value=3,
                        max_value=20, value=3, step=1, key="g_n",
                        help="Setiap benda uji diuji dengan gaya normal "
                             "yang berbeda.")

    st.write("Data tiap benda uji")
    daftar_N, daftar_T, valid = [], [], True
    for i in range(n):
        d_N, d_T = SAMPEL_A[i] if i < len(SAMPEL_A) else ("", "")
        col1, col2 = st.columns(2)
        N = input_angka(f"Benda uji {i + 1}: gaya normal N (N)", f"g_N{i}",
                        d_N, lambda v: v <= 0,
                        "N harus lebih besar dari 0", wadah=col1)
        T = input_angka(f"Benda uji {i + 1}: gaya geser puncak T (N)",
                        f"g_T{i}", d_T, lambda v: v <= 0,
                        "T harus lebih besar dari 0", wadah=col2)
        if N is None or T is None:
            valid = False
        daftar_N.append(N)
        daftar_T.append(T)

    if A_cm2 is None or not valid:
        st.info("Lengkapi semua isian dengan nilai yang valid untuk melihat "
                "hasil.")
        return

    h = hitung_geser(A_cm2, daftar_N, daftar_T)
    if h is None:
        st.error("Gaya normal harus bervariasi, data tidak dapat "
                 "diregresi.")
        return

    st.divider()
    st.subheader("Hasil uji geser langsung")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kohesi c (kN/m²)", fmt(h["c"]),
              help="Perpotongan garis keruntuhan dengan sumbu τ (c = a).")
    m2.metric("Sudut geser dalam φ (°)", fmt(h["phi"]),
              help="φ = arctan b, dengan b kemiringan garis regresi.")
    m3.metric("b (kemiringan)", fmt(h["b"], 4))
    m4.metric("a (perpotongan)", fmt(h["a"]))
    st.success(f"Persamaan garis keruntuhan: τ = {fmt(h['c'])} + σ tan "
               f"{fmt(h['phi'])}°")

    if h["c"] < 0:
        st.warning("Nilai c negatif. Secara fisik kohesi tidak bisa "
                   "negatif; periksa kembali data uji atau pertimbangkan "
                   "untuk memakai c = 0.")
    if h["phi"] < 0 or h["phi"] > 50:
        st.warning("Nilai φ berada di luar kisaran yang lazim (0° sampai "
                   "sekitar 50°). Periksa kembali data yang dimasukkan.")

    # kesimpulan
    st.subheader("Kesimpulan")
    for paragraf in keterangan_geser(h["c"], h["phi"]):
        st.write(paragraf)

    # tabel perhitungan
    st.write("Tabel perhitungan regresi")
    baris = [{"No": str(i + 1),
              "σ (kN/m²)": fmt_ribuan(h["sigma"][i]),
              "τ (kN/m²)": fmt_ribuan(h["tau"][i]),
              "σ²": fmt_ribuan(h["sigma"][i] ** 2),
              "σ·τ": fmt_ribuan(h["sigma"][i] * h["tau"][i])}
             for i in range(h["n"])]
    baris.append({"No": "Σ",
                  "σ (kN/m²)": fmt_ribuan(h["sum_sigma"]),
                  "τ (kN/m²)": fmt_ribuan(h["sum_tau"]),
                  "σ²": fmt_ribuan(h["sum_sigma2"]),
                  "σ·τ": fmt_ribuan(h["sum_sigma_tau"])})
    st.dataframe(pd.DataFrame(baris), hide_index=True)

    # grafik titik data dan garis keruntuhan
    st.write("Grafik garis keruntuhan (diagram σ–τ)")
    s_maks = max(h["sigma"]) * 1.1
    titik = pd.DataFrame({"σ (kN/m²)": h["sigma"], "τ (kN/m²)": h["tau"]})
    garis = pd.DataFrame({"σ (kN/m²)": [0.0, s_maks],
                          "τ (kN/m²)": [h["a"], h["a"] + h["b"] * s_maks]})
    grafik = (
        alt.Chart(garis).mark_line().encode(
            x=alt.X("σ (kN/m²):Q", scale=alt.Scale(domain=[0, s_maks])),
            y="τ (kN/m²):Q")
        + alt.Chart(titik).mark_point(size=90, filled=True).encode(
            x="σ (kN/m²):Q", y="τ (kN/m²):Q")
    )
    st.altair_chart(grafik)
    st.caption("Titik adalah data tiap benda uji, garis adalah hasil "
               "regresi. Garis memotong sumbu τ di c.")

    with st.expander("Lihat perhitungannya"):
        st.code(
            f"A = {fmt(A_cm2)} cm2 = {fmt(h['A'], 4)} m2\n"
            f"\n"
            f"Benda uji 1:\n"
            f"  sigma = N / A = {fmt(daftar_N[0])} / {fmt(h['A'], 4)}"
            f" = {fmt(h['sigma'][0])} kN/m2\n"
            f"  tau   = T / A = {fmt(daftar_T[0])} / {fmt(h['A'], 4)}"
            f" = {fmt(h['tau'][0])} kN/m2\n"
            f"\n"
            f"S = n x Σσ² - (Σσ)²\n"
            f"  = {h['n']} x {fmt_ribuan(h['sum_sigma2'])}"
            f" - ({fmt_ribuan(h['sum_sigma'])})²\n"
            f"  = {fmt_ribuan(h['S'])}\n"
            f"\n"
            f"b = (n x Σστ - Σσ x Στ) / S\n"
            f"  = ({h['n']} x {fmt_ribuan(h['sum_sigma_tau'])}"
            f" - {fmt_ribuan(h['sum_sigma'])} x {fmt_ribuan(h['sum_tau'])})"
            f" / {fmt_ribuan(h['S'])}\n"
            f"  = {fmt(h['b'], 4)}\n"
            f"\n"
            f"a = (Στ - b x Σσ) / n\n"
            f"  = ({fmt_ribuan(h['sum_tau'])} - {fmt(h['b'], 4)} x "
            f"{fmt_ribuan(h['sum_sigma'])}) / {h['n']}\n"
            f"  = {fmt(h['a'])} kN/m2\n"
            f"\n"
            f"c   = a = {fmt(h['c'])} kN/m2\n"
            f"phi = arctan({fmt(h['b'], 4)}) = {fmt(h['phi'])} derajat",
            language="text",
        )
        st.caption("Perhitungan memakai angka tanpa pembulatan; tampilan "
                   "dibulatkan, sehingga hitung ulang dengan angka "
                   "bulatan bisa berselisih sangat kecil.")


# ======================================================================
# TAB UJI TEKAN BEBAS
# ======================================================================
def tab_tekan():
    st.subheader("Uji tekan bebas: qu, cu, dan konsistensi tanah")
    st.write("Isi ukuran benda uji dan jumlah pembacaan, lalu isi "
             "deformasi aksial ΔL dan beban aksial P untuk setiap "
             "pembacaan.")

    c1, c2, c3 = st.columns(3)
    D = input_angka("Diameter benda uji D (cm)", "t_D", "3,8",
                    lambda v: v <= 0, "D harus lebih besar dari 0",
                    wadah=c1)
    L0_cm = input_angka("Tinggi awal L0 (cm)", "t_L0", "7,6",
                        lambda v: v <= 0, "L0 harus lebih besar dari 0",
                        "Perbandingan tinggi terhadap diameter yang lazim "
                        "sekitar 2 sampai 2,5.", wadah=c2)
    n = c3.number_input("Jumlah pembacaan n", min_value=1, max_value=50,
                        value=6, step=1, key="t_n")

    st.write("Data tiap pembacaan")
    daftar_dL, daftar_P, valid = [], [], True
    L0_mm = L0_cm * 10 if L0_cm is not None else None
    for i in range(n):
        d_dL, d_P = SAMPEL_B[i] if i < len(SAMPEL_B) else ("", "")
        col1, col2 = st.columns(2)
        dL = input_angka(
            f"Pembacaan {i + 1}: deformasi aksial ΔL (mm)", f"t_dL{i}",
            d_dL,
            lambda v: v < 0 or (L0_mm is not None and v >= L0_mm),
            "ΔL tidak boleh negatif dan harus lebih kecil dari L0",
            wadah=col1)
        P = input_angka(f"Pembacaan {i + 1}: beban aksial P (N)",
                        f"t_P{i}", d_P, lambda v: v < 0,
                        "P tidak boleh negatif", wadah=col2)
        if dL is None or P is None:
            valid = False
        daftar_dL.append(dL)
        daftar_P.append(P)

    if D is None or L0_cm is None or not valid:
        st.info("Lengkapi semua isian dengan nilai yang valid untuk melihat "
                "hasil.")
        return

    h = hitung_tekan(D, L0_cm, daftar_dL, daftar_P)

    st.divider()
    st.subheader("Hasil uji tekan bebas")
    m1, m2, m3 = st.columns(3)
    m1.metric("Kuat tekan bebas qu (kN/m²)", fmt(h["qu"]),
              help="Tegangan aksial terbesar dari seluruh pembacaan.")
    m2.metric("Kohesi tak terdrainase cu (kN/m²)", fmt(h["cu"]),
              help="cu = qu / 2, karena pada kondisi tak terdrainase "
                   "φu = 0.")
    m3.metric("Konsistensi tanah", h["jenis"])
    st.caption(f"Luas penampang awal A0 = {fmt(h['A0'])} cm², "
               f"tinggi awal L0 = {fmt(h['L0'], 1)} mm.")

    if h["idx_maks"] == len(h["sigma"]) - 1 and len(h["sigma"]) > 1:
        st.warning("Tegangan terbesar ada di pembacaan terakhir, jadi "
                   "puncak kurva mungkin belum tercapai. Bila ada "
                   "pembacaan lanjutan, tambahkan agar qu tidak "
                   "terlalu kecil.")

    # kesimpulan
    st.subheader("Kesimpulan")
    for paragraf in keterangan_tekan(h["qu"], h["cu"], h["jenis"]):
        st.write(paragraf)

    # tabel perhitungan
    st.write("Tabel perhitungan")
    tabel = [{"No": str(i + 1),
              "ΔL (mm)": fmt(daftar_dL[i]),
              "ε": fmt(h["eps"][i], 4),
              "A (cm²)": fmt(h["A"][i]),
              "P (N)": fmt(daftar_P[i], 1),
              "σ (kN/m²)": fmt(h["sigma"][i]),
              "Catatan": "σ terbesar (qu)" if i == h["idx_maks"] else ""}
             for i in range(len(daftar_dL))]
    st.dataframe(pd.DataFrame(tabel), hide_index=True)

    # grafik tegangan-regangan
    st.write("Grafik tegangan–regangan")
    df = pd.DataFrame({"Regangan ε (%)": [e * 100 for e in h["eps"]],
                       "σ (kN/m²)": h["sigma"]})
    st.line_chart(df, x="Regangan ε (%)", y="σ (kN/m²)")
    st.caption("Puncak kurva adalah kuat tekan bebas qu.")

    # klasifikasi
    st.write("Konsistensi tanah menurut Tabel 2.1")
    st.dataframe(
        pd.DataFrame([{"Konsistensi": nama, "qu (kN/m²)": rentang,
                       "Hasil": "◄ tanah ini" if nama == h["jenis"] else ""}
                      for _, nama, rentang in TABEL_KONSISTENSI]),
        hide_index=True)

    i = h["idx_maks"]
    with st.expander("Lihat perhitungannya"):
        st.code(
            f"A0 = π x D² / 4 = π x {fmt(D)}² / 4 = {fmt(h['A0'])} cm2\n"
            f"L0 = {fmt(L0_cm)} cm = {fmt(h['L0'], 1)} mm\n"
            f"\n"
            f"Pembacaan {i + 1} (σ terbesar):\n"
            f"  ε     = ΔL / L0 = {fmt(daftar_dL[i])} / "
            f"{fmt(h['L0'], 1)} = {fmt(h['eps'][i], 4)}\n"
            f"  A     = A0 / (1 - ε) = {fmt(h['A0'])} / "
            f"(1 - {fmt(h['eps'][i], 4)}) = {fmt(h['A'][i])} cm2\n"
            f"  σ     = 10 x P / A = 10 x {fmt(daftar_P[i], 1)} / "
            f"{fmt(h['A'][i])} = {fmt(h['sigma'][i])} kN/m2\n"
            f"\n"
            f"qu = {fmt(h['qu'])} kN/m2\n"
            f"cu = qu / 2 = {fmt(h['qu'])} / 2 = {fmt(h['cu'])} kN/m2\n"
            f"Konsistensi: {h['jenis']}",
            language="text",
        )
        st.caption("Faktor 10 muncul karena 1 N/cm² = 10 kN/m². "
                   "Perhitungan memakai angka tanpa pembulatan; tampilan "
                   "dibulatkan.")


# ======================================================================
# HALAMAN UTAMA
# ======================================================================
st.set_page_config(page_title="Program Analisis Parameter Kuat Geser Tanah",
                   layout="wide")

st.title("Program Analisis Parameter Kuat Geser Tanah")
st.write("Program untuk mengolah data uji geser langsung (kohesi c dan "
         "sudut geser dalam φ) dan uji tekan bebas (qu, cu, dan "
         "konsistensi tanah lempung).")

tabs = st.tabs(["Panduan", "Uji Geser Langsung", "Uji Tekan Bebas"])
with tabs[0]:
    tab_panduan()
with tabs[1]:
    tab_geser()
with tabs[2]:
    tab_tekan()

st.divider()
st.caption(f"{NAMA_PEMBUAT}. Hasil berupa perhitungan dari data yang "
           "dimasukkan.")
