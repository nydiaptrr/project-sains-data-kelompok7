"""Peramalan dan Klasifikasi Uang Kartal yang Diedarkan (UYD) di Indonesia.

Dashboard hasil penelitian (ARIMA, ARIMAX, Regresi Logistik Multinomial) dan
simulasi peramalan interaktif. Semua angka pada tab hasil dibaca dari berkas CSV
keluaran notebook (folder data/). Tab simulasi melatih ulang model dengan
spesifikasi yang sama seperti pada laporan.
"""
from pathlib import Path
import warnings
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
D = Path(__file__).parent
BLUE, ORANGE, GREEN, GREY, NAVY = "#1B7DD6", "#F28C1E", "#2E9E5B", "#9AA7B8", "#0B2A5B"
BLN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
LABELS = ["Menurun", "Stabil", "Meningkat"]
TRAIN_END = "2023-12-01"

st.set_page_config(page_title="UYD: ARIMAX dan Regresi Logistik", page_icon="📈", layout="wide")


def idm(t):
    t = pd.Timestamp(t)
    return f"{BLN[t.month - 1]} {t.year}"


def rp(v, d=0):
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def dec(v, d=1):
    """Format angka dengan koma desimal dan pembulatan HALF_UP."""
    if pd.isna(v):
        return "–"
    q = Decimal(1).scaleb(-d)
    return f"{Decimal(str(float(v))).quantize(q, rounding=ROUND_HALF_UP):.{d}f}".replace(".", ",")


@st.cache_data
def load():
    data = pd.read_csv(D / "dataset_bersih.csv", parse_dates=["Periode"]).set_index("Periode")
    fore = pd.read_csv(D / "hasil_peramalan_testing.csv", parse_dates=["Periode"]).set_index("Periode")
    cls = pd.read_csv(D / "klasifikasi_prediksi_testing.csv", parse_dates=["Periode"]).set_index("Periode")
    out = dict(
        data=data, fore=fore, cls=cls,
        met=pd.read_csv(D / "perbandingan_metrik.csv", index_col=0),
        met1=pd.read_csv(D / "perbandingan_metrik_satu_langkah.csv", index_col=0),
        base=pd.read_csv(D / "baseline_peramalan.csv", index_col=0),
        auc=pd.read_csv(D / "klasifikasi_auc_ap.csv"),
        rep=pd.read_csv(D / "klasifikasi_report.csv", index_col=0),
        fitur=pd.read_csv(D / "klasifikasi_perbandingan_fitur.csv"),
        koef=pd.read_csv(D / "klasifikasi_koefisien.csv", index_col=0),
        rob=pd.read_csv(D / "analisis_kekokohan_idulfitri.csv"),
        kx=pd.read_csv(D / "koefisien_x_arimax.csv", index_col=0),
        thn=pd.read_csv(D / "ringkasan_tahunan.csv"),
    )
    return out


R = load()
df = R["data"]
g = df["UYD"].pct_change() * 100
SIGMA = g.loc[:TRAIN_END].std()
LOW, HIGH = -0.5 * SIGMA, 0.5 * SIGMA


def to_class(x):
    return "Menurun" if x < LOW else ("Meningkat" if x > HIGH else "Stabil")


# ------------------------------------------------------------------ model interaktif
@st.cache_resource(show_spinner="Melatih model SARIMAX (sekali saja, sekitar beberapa detik)...")
def fit_models(last_period: str):
    y = df["lnUYD"]
    arima = SARIMAX(y, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12), trend="n").fit(disp=False, maxiter=300)
    arimax = SARIMAX(y, exog=df[["EM_T"]], order=(2, 1, 1), seasonal_order=(0, 1, 1, 12), trend="n").fit(disp=False, maxiter=300)
    return arima, arimax


@st.cache_resource(show_spinner="Melatih regresi logistik multinomial...")
def fit_logit(last_period: str):
    lnx = np.log(df["EMONEY"]).diff()
    lo, hi = lnx.loc[:TRAIN_END].quantile([0.01, 0.99])
    lnx_w = lnx.clip(lo, hi)
    m = df.index.month
    F = pd.DataFrame(index=df.index)
    F["g_lag1"], F["g_lag2"], F["g_lag12"] = g.shift(1), g.shift(2), g.shift(12)
    F["dlnx_lag1"] = lnx_w.shift(1)
    F["bulan_sin"], F["bulan_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    kelas = pd.cut(g, [-np.inf, LOW, HIGH, np.inf], labels=LABELS)
    data = F.join(kelas.rename("kelas")).dropna()
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=10, class_weight="balanced", max_iter=5000))
    pipe.fit(data.drop(columns="kelas"), data["kelas"].astype(str))
    nxt = df.index[-1] + pd.offsets.MonthBegin(1)
    x_next = pd.DataFrame([{
        "g_lag1": g.iloc[-1], "g_lag2": g.iloc[-2], "g_lag12": g.iloc[-12],
        "dlnx_lag1": lnx_w.iloc[-1],
        "bulan_sin": np.sin(2 * np.pi * nxt.month / 12), "bulan_cos": np.cos(2 * np.pi * nxt.month / 12),
    }])
    proba = pd.Series(pipe.predict_proba(x_next)[0], index=pipe.classes_).reindex(LABELS)
    return proba, nxt, len(data)


# ------------------------------------------------------------------ header
st.title("Peramalan dan Klasifikasi Uang Kartal yang Diedarkan (UYD) di Indonesia")
st.caption(
    "Berdasarkan transaksi uang elektronik dengan ARIMAX dan Regresi Logistik Multinomial · "
    f"Data bulanan Bank Indonesia (SPIP), {idm(df.index.min())} – {idm(df.index.max())} ({len(df)} observasi) · "
    "Program Studi Sains Data, Institut Teknologi Sumatera"
)

tabs = st.tabs(["Ringkasan", "Data dan EDA", "Peramalan", "Klasifikasi", "Uji kekokohan", "Simulasi"])

# ------------------------------------------------------------------ 1 Ringkasan
with tabs[0]:
    met, base = R["met"], R["base"]
    arima_rmse, arimax_rmse = met.iloc[0, 1], met.iloc[1, 1]
    c = st.columns(4)
    c[0].metric("RMSE ARIMAX (32 bulan)", f"Rp{rp(arimax_rmse)} miliar", f"{dec((arimax_rmse / arima_rmse - 1) * 100, 1)}% vs ARIMA", delta_color="inverse")
    c[1].metric("sMAPE ARIMAX", f"{dec(met.iloc[1, 2], 2)}%", f"ARIMA {dec(met.iloc[0, 2], 2)}%", delta_color="off")
    acc = R["fitur"].set_index("Model")
    b_row = acc.loc["B. E-money lag-1 (UTAMA)"]
    c[2].metric("Akurasi klasifikasi (Model B)", f"{dec(b_row['Akurasi'] * 100, 1)}%", f"baseline {dec(acc.loc['Baseline kelas mayoritas', 'Akurasi'] * 100, 1)}%", delta_color="off")
    c[3].metric("Macro-F1 / AUC makro", f"{dec(b_row['Macro-F1'], 3)} / {dec(R['auc'].iloc[-1]['AUC (OvR)'], 3)}")

    st.markdown(
        """
**Pertanyaan penelitian.** Apakah nilai transaksi uang elektronik membantu meramalkan dan mengklasifikasikan
perubahan bulanan UYD? Pada 32 bulan testing (Jan 2024 – Agt 2026), ARIMAX lebih akurat daripada ARIMA, tetapi
keunggulannya menyusut dari 27,6% menjadi 3,5% setelah efek hari raya Idulfitri dikontrol (tab *Uji kekokohan*).
Hasilnya adalah asosiasi, bukan hubungan sebab-akibat.
        """
    )
    st.subheader("Perbandingan model pada 32 bulan testing")
    cmp = pd.concat([met, base.iloc[:2]])
    cmp.index = [i.replace("[12]", "₁₂") for i in cmp.index]
    st.dataframe(cmp.style.format({
        "MAE (Rp miliar)": lambda v: rp(v, 0),
        "RMSE (Rp miliar)": lambda v: rp(v, 0),
        "sMAPE (%)": lambda v: dec(v, 2),
    }), width="stretch")

# ------------------------------------------------------------------ 2 Data dan EDA
with tabs[1]:
    st.subheader("Deret waktu UYD dan nilai transaksi uang elektronik")
    fig = go.Figure()
    fig.add_scatter(x=df.index, y=df["UYD"] / 1e3, name="UYD (Rp triliun)", line=dict(color=BLUE))
    fig.add_scatter(x=df.index, y=df["EM_T"], name="Uang elektronik (Rp triliun)", line=dict(color=ORANGE))
    fig.add_vrect(x0=pd.Timestamp("2024-01-01"), x1=df.index.max(), fillcolor=ORANGE, opacity=0.08, line_width=0, annotation_text="testing", annotation_position="top left")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.1), yaxis_title="Rp triliun")
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Perubahan UYD rata-rata per bulan (%)**")
        sea = g.groupby(g.index.month).mean()
        fig = go.Figure(go.Bar(x=BLN, y=sea.values, marker_color=[ORANGE if v > 0 else BLUE for v in sea.values]))
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Desember menjadi bulan dengan kenaikan terbesar dan Januari dengan penurunan terbesar.")
    with c2:
        st.markdown("**Rasio uang elektronik terhadap UYD per tahun**")
        t = R["thn"]
        fig = go.Figure(go.Scatter(x=t["Periode"], y=t["e-money / UYD (%)"], mode="lines+markers", line=dict(color=GREEN)))
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="%")
        st.plotly_chart(fig, width="stretch")
        st.caption("Rasio naik dari sekitar 0,03% (2011) menjadi 23,6% (2025), sementara UYD tetap naik.")

    st.markdown("**Korelasi UYD dengan uang elektronik**")
    lg = np.log(df[["UYD", "EMONEY"]]).diff()
    lg19 = lg.loc["2019-07-01":]
    pe = pd.DataFrame({
        "Ukuran": ["Level (semua periode)", "Pertumbuhan bulanan", "Pertumbuhan bulanan sejak Jul 2019"],
        "Pearson": [df["UYD"].corr(df["EMONEY"]),
                    lg["UYD"].corr(lg["EMONEY"]),
                    lg19["UYD"].corr(lg19["EMONEY"])],
    })
    st.dataframe(pe.style.format({"Pearson": lambda v: dec(v, 3)}), hide_index=True)
    st.caption("Korelasi level tinggi karena kedua deret sama-sama bertren naik, sehingga tidak dipakai sebagai bukti hubungan.")

# ------------------------------------------------------------------ 3 Peramalan
with tabs[2]:
    f = R["fore"]
    st.subheader("Aktual vs peramalan, 32 bulan testing")
    show_ci = st.checkbox("Tampilkan interval 95% ARIMAX", value=True)
    hist = df.loc["2022-01-01":TRAIN_END]
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist["UYD"] / 1e3, name="Training (aktual)", line=dict(color=GREY))
    if show_ci:
        fig.add_scatter(x=f.index, y=f["ARIMAX_atas"] / 1e3, line=dict(width=0), mode="lines", showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=f.index, y=f["ARIMAX_bawah"] / 1e3, fill="tonexty", fillcolor="rgba(27,125,214,0.15)", line=dict(width=0), mode="lines", name="Interval 95% ARIMAX", hoverinfo="skip")
    fig.add_scatter(x=f.index, y=f["Aktual"] / 1e3, name="Aktual", line=dict(color=NAVY, width=3))
    fig.add_scatter(x=f.index, y=f["ARIMAX"] / 1e3, name="ARIMAX", line=dict(color=BLUE, dash="dash"))
    fig.add_scatter(x=f.index, y=f["ARIMA"] / 1e3, name="ARIMA", line=dict(color=ORANGE, dash="dash"))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="UYD (Rp triliun)", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Metrik multi-step (peramalan bersyarat)**")
        m = pd.concat([R["met"], R["base"].iloc[:2]])
        st.dataframe(m.style.format({
            "MAE (Rp miliar)": lambda v: rp(v, 2),
            "RMSE (Rp miliar)": lambda v: rp(v, 2),
            "sMAPE (%)": lambda v: dec(v, 2),
        }), width="stretch")
    with c2:
        st.markdown("**Metrik satu langkah ke depan**")
        m1 = pd.concat([R["met1"], R["base"].iloc[2:]])
        st.dataframe(m1.style.format({
            "MAE (Rp miliar)": lambda v: rp(v, 2),
            "RMSE (Rp miliar)": lambda v: rp(v, 2),
            "sMAPE (%)": lambda v: dec(v, 2),
        }), width="stretch")
    ax_better = int((f["Galat ARIMAX"].abs() < f["Galat ARIMA"].abs()).sum())
    m1 = R["met1"]
    st.caption(
        f"ARIMAX lebih dekat ke nilai aktual daripada ARIMA pada {ax_better} dari {len(f)} bulan. "
        f"Pada horizon satu langkah, RMSE ARIMA sedikit lebih rendah ({rp(m1.iloc[0, 1], 0)} vs {rp(m1.iloc[1, 1], 0)}), sedangkan MAE dan sMAPE ARIMAX sedikit lebih rendah. "
        "Peramalan bersyarat memakai nilai uang elektronik aktual pada periode testing."
    )
    st.markdown("**Galat per bulan (% dari aktual)**")
    fig = go.Figure()
    fig.add_scatter(x=f.index, y=f["Galat % ARIMA"], name="ARIMA", line=dict(color=ORANGE), mode="lines+markers")
    fig.add_scatter(x=f.index, y=f["Galat % ARIMAX"], name="ARIMAX", line=dict(color=BLUE), mode="lines+markers")
    fig.add_hline(y=0, line_color=NAVY, line_width=1)
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="%")
    st.plotly_chart(fig, width="stretch")
    with st.expander("Tabel peramalan lengkap"):
        tb = f[["Aktual", "ARIMA", "ARIMAX", "Galat ARIMA", "Galat ARIMAX", "Galat % ARIMA", "Galat % ARIMAX"]].copy()
        tb.index = [idm(i) for i in tb.index]
        st.dataframe(tb.style.format("{:,.1f}"), width="stretch")
    kx = R["kx"].iloc[0]
    st.info(f"Koefisien uang elektronik pada ARIMAX: {dec(kx['Koefisien'], 4)} (p = {dec(kx['p-value'], 3)}). Tandanya positif, sehingga tidak ada indikasi uang elektronik menggantikan uang tunai.")

# ------------------------------------------------------------------ 4 Klasifikasi
with tabs[3]:
    st.subheader("Regresi logistik multinomial (Model B: uang elektronik lag-1)")
    st.markdown(
        f"Kelas ditentukan dari perubahan bulanan UYD memakai ambang ±0,5 simpangan baku data training "
        f"(**±{dec(abs(HIGH), 2)}%**): *Menurun*, *Stabil*, *Meningkat*." 
    )
    cl = R["cls"]
    cm = pd.crosstab(cl["Kelas aktual"], cl["Kelas prediksi"]).reindex(index=LABELS, columns=LABELS, fill_value=0)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Confusion matrix (aktual × prediksi)**")
        fig = go.Figure(go.Heatmap(z=cm.values, x=LABELS, y=LABELS, colorscale=[[0, "#EEF4FB"], [1, BLUE]], text=cm.values, texttemplate="%{text}", showscale=False))
        fig.update_yaxes(autorange="reversed", title="Aktual")
        fig.update_xaxes(title="Prediksi")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Perbandingan set fitur**")
        fitur = R["fitur"].copy()
        fitur["C terbaik"] = fitur["C terbaik"].apply(lambda v: "–" if pd.isna(v) else dec(v, 1))
        fitur["Akurasi"] = fitur["Akurasi"].map(lambda v: dec(v, 3))
        fitur["Macro-F1"] = fitur["Macro-F1"].map(lambda v: dec(v, 3))
        st.dataframe(fitur, hide_index=True, width="stretch")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Laporan klasifikasi**")
        rep_show = R["rep"].copy()
        for col in ["precision", "recall", "f1-score"]:
            rep_show[col] = rep_show[col].map(lambda v: dec(v, 3))
        total_n = int(rep_show.loc[["Menurun", "Stabil", "Meningkat"], "support"].astype(float).sum())
        rep_show["support"] = rep_show["support"].map(lambda v: "–" if pd.isna(v) else str(int(v)))
        if "accuracy" in rep_show.index:
            rep_show.loc["accuracy", "support"] = str(total_n)
        st.dataframe(rep_show, width="stretch")
    with c4:
        st.markdown("**AUC dan Average Precision (one-vs-rest)**")
        auc_show = R["auc"].copy()
        auc_show["Jumlah bulan (n)"] = auc_show["Jumlah bulan (n)"].apply(lambda v: "–" if pd.isna(v) else str(int(v)))
        for col in ["AUC (OvR)", "Average Precision", "Prevalensi (baseline AP)"]:
            auc_show[col] = auc_show[col].map(lambda v: "–" if pd.isna(v) else dec(v, 3))
        st.dataframe(auc_show, hide_index=True, width="stretch")
    wrong = cl[~cl["Benar"]]
    acc_f = R["fitur"].set_index("Model")
    a_f1 = acc_f.loc["A. Tanpa e-money", "Macro-F1"]
    b_f1 = acc_f.loc["B. E-money lag-1 (UTAMA)", "Macro-F1"]
    st.caption(
        f"{len(wrong)} bulan salah diklasifikasikan ({', '.join(idm(i) for i in wrong.index)}), semuanya berkelas aktual Stabil. "
        f"Model A (tanpa uang elektronik) memperoleh macro-F1 {dec(a_f1, 3)}, sedikit lebih tinggi daripada Model B ({dec(b_f1, 3)})."
    )
    st.markdown("**Prediksi bulanan pada periode testing**")
    tb = cl.copy()
    tb.index = [idm(i) for i in tb.index]
    tb["Perubahan aktual (%)"] = tb["Perubahan aktual (%)"].map(lambda v: dec(v, 2))
    for col in [c for c in tb.columns if c.startswith("P(")]:
        tb[col] = tb[col].map(lambda v: dec(v, 3))
    st.dataframe(tb, width="stretch")

# ------------------------------------------------------------------ 5 Uji kekokohan
with tabs[4]:
    st.subheader("Apakah keunggulan ARIMAX bertahan setelah efek Idulfitri dikontrol?")
    rob = R["rob"]
    fig = go.Figure(go.Bar(
        x=rob["Model"], y=rob["RMSE multi-step"] / 1e3,
        marker_color=[ORANGE, BLUE, "#F7B96A", "#7FB4EA"],
        text=[rp(v / 1e3, 1) for v in rob["RMSE multi-step"]], textposition="outside"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="RMSE multi-step (Rp triliun)")
    st.plotly_chart(fig, width="stretch")
    a, b = rob.loc[2, "RMSE multi-step"], rob.loc[3, "RMSE multi-step"]
    unggul = (1 - R['met'].iloc[1, 1] / R['met'].iloc[0, 1]) * 100
    susut = (1 - b / a) * 100
    st.markdown(
        f"Tanpa dummy Idulfitri, ARIMAX unggul **{dec(unggul, 1)}%** atas ARIMA. "
        f"Setelah dummy ditambahkan ke kedua model, keunggulan menyusut menjadi **{dec(susut, 1)}%**, "
        "dan koefisien uang elektronik tidak lagi signifikan (p = 0,765). Sebagian asosiasi yang tampak pada model utama "
        "mencerminkan pola hari raya."
    )
    rob_show = rob.copy()
    for col in ["AIC", "BIC"]:
        rob_show[col] = rob_show[col].map(lambda v: dec(v, 1))
    rob_show["LB p(24)"] = rob_show["LB p(24)"].map(lambda v: dec(v, 3))
    for col in ["RMSE multi-step", "RMSE satu langkah"]:
        rob_show[col] = rob_show[col].map(lambda v: rp(v, 0))
    for col in ["sMAPE multi-step (%)", "sMAPE satu langkah (%)"]:
        rob_show[col] = rob_show[col].map(lambda v: dec(v, 2))
    st.dataframe(rob_show, hide_index=True, width="stretch")

# ------------------------------------------------------------------ 6 Simulasi
with tabs[5]:
    st.subheader("Simulasi peramalan UYD")
    nxt_preview = df.index[-1] + pd.offsets.MonthBegin(1)
    if nxt_preview < pd.Timestamp.today().normalize():
        st.warning(
            f"Data berakhir {idm(df.index.max())}. Simulasi dimulai {idm(nxt_preview)}; "
            "ini bulan setelah data terakhir, bukan forecast bulan berjalan. "
            "Perbarui dataset untuk hasil terkini."
        )
    st.markdown(
        "Model dilatih ulang dengan **seluruh data** (sampai bulan terakhir pada dataset) memakai spesifikasi yang sama "
        "seperti laporan: ARIMA (1,1,1)(1,1,1)₁₂ dan ARIMAX (2,1,1)(0,1,1)₁₂ pada ln(UYD). "
        "Karena data pelatihannya lebih panjang, parameternya sedikit berbeda dari model pada laporan (training sampai Des 2023)."
    )
    arima_m, arimax_m = fit_models(str(df.index.max()))
    c1, c2 = st.columns(2)
    h = c1.slider("Horizon peramalan (bulan)", 1, 12, 6)
    g_def = float(np.round(np.log(df["EM_T"]).diff().iloc[-12:].mean() * 100, 1))
    gr = c2.slider("Pertumbuhan uang elektronik per bulan (skenario, %)", -5.0, 10.0, g_def, 0.1,
                   help="Nilai awal = rata-rata pertumbuhan 12 bulan terakhir. ARIMAX memerlukan nilai uang elektronik masa depan, sehingga peramalannya bersyarat pada skenario ini.")
    idx = pd.date_range(df.index.max() + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    em0 = float(df["EM_T"].iloc[-1])
    scen = pd.DataFrame({"Periode": [idm(i) for i in idx], "Uang elektronik (Rp triliun)": [em0 * (1 + gr / 100) ** (k + 1) for k in range(h)]})
    scen["Uang elektronik (Rp triliun)"] = scen["Uang elektronik (Rp triliun)"].round(1)
    with st.expander("Ubah nilai uang elektronik per bulan secara manual"):
        scen = st.data_editor(scen, disabled=["Periode"], hide_index=True, width="stretch")
    ex = pd.DataFrame({"EM_T": scen["Uang elektronik (Rp triliun)"].astype(float).values}, index=idx)

    fa = arima_m.get_forecast(h)
    fx = arimax_m.get_forecast(h, exog=ex)
    ci_x = np.exp(fx.conf_int(alpha=0.05))
    path_a, path_x = np.exp(fa.predicted_mean.values), np.exp(fx.predicted_mean.values)

    hist = df["UYD"].iloc[-48:]
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist / 1e3, name="Aktual", line=dict(color=NAVY, width=3))
    fig.add_scatter(x=idx, y=ci_x.iloc[:, 1].values / 1e3, line=dict(width=0), mode="lines", showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=idx, y=ci_x.iloc[:, 0].values / 1e3, fill="tonexty", fillcolor="rgba(27,125,214,0.15)", line=dict(width=0), mode="lines", name="Interval 95% ARIMAX", hoverinfo="skip")
    x_link = [hist.index[-1]] + list(idx)
    fig.add_scatter(x=x_link, y=np.r_[hist.iloc[-1], path_x] / 1e3, name="ARIMAX", line=dict(color=BLUE, dash="dash"), mode="lines+markers")
    fig.add_scatter(x=x_link, y=np.r_[hist.iloc[-1], path_a] / 1e3, name="ARIMA", line=dict(color=ORANGE, dash="dash"), mode="lines+markers")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="UYD (Rp triliun)", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")

    prev = np.concatenate([[df["UYD"].iloc[-1]], path_x[:-1]])
    chg = (path_x / prev - 1) * 100
    out = pd.DataFrame({
        "Periode": [idm(i) for i in idx],
        "UYD ARIMA (Rp miliar)": path_a, "UYD ARIMAX (Rp miliar)": path_x,
        "Bawah 95% ARIMAX": ci_x.iloc[:, 0].values, "Atas 95% ARIMAX": ci_x.iloc[:, 1].values,
        "Perubahan ARIMAX (%)": chg, "Kelas dari ARIMAX": [to_class(v) for v in chg],
    })
    st.dataframe(out.style.format({
        "UYD ARIMA (Rp miliar)": lambda v: rp(v, 0),
        "UYD ARIMAX (Rp miliar)": lambda v: rp(v, 0),
        "Bawah 95% ARIMAX": lambda v: rp(v, 0),
        "Atas 95% ARIMAX": lambda v: rp(v, 0),
        "Perubahan ARIMAX (%)": lambda v: dec(v, 2),
    }), hide_index=True, width="stretch")
    st.caption(f"Kelas dari ARIMAX memakai ambang yang sama dengan klasifikasi: Menurun < {dec(LOW, 2)}%, Stabil sampai +{dec(HIGH, 2)}%, Meningkat di atasnya.")

    st.markdown("---")
    st.subheader("Klasifikasi bulan setelah data terakhir")
    proba, nxt, n_obs = fit_logit(str(df.index.max()))
    cc1, cc2 = st.columns([1, 1])
    with cc1:
        st.metric(f"Kelas paling mungkin untuk {idm(nxt)} (bulan setelah data terakhir)", proba.idxmax(), f"peluang {dec(proba.max() * 100, 0)}%", delta_color="off")
        st.caption(f"Model B (C = 10, kelas seimbang) dilatih ulang pada {n_obs} observasi. Fitur: pertumbuhan UYD lag 1, 2, 12, pertumbuhan uang elektronik lag 1, dan bulan (sin, cos).")
    with cc2:
        fig = go.Figure(go.Bar(x=proba.values * 100, y=LABELS, orientation="h", marker_color=[BLUE, GREY, ORANGE], text=[f"{v * 100:.0f}%" for v in proba.values], textposition="outside"))
        fig.update_xaxes(range=[0, 110], title="Peluang (%)")
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")