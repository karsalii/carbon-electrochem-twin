from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Süperkapasitör Destekli Elektro-Fenton Dijital İkiz",
    layout="wide",
)

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


water_df = load_csv(DATA_DIR / "data_water_treatment.csv")
carbon_df = load_csv(DATA_DIR / "data_carbon_energy.csv")
pareto_w = load_csv(OUT_DIR / "pareto_water.csv")
pareto_c = load_csv(OUT_DIR / "pareto_carbon.csv")

st.title("Süperkapasitör Destekli Akıllı Elektro-Fenton Sistemi")
st.caption(
    "Ankara Üniversitesi Kimya Mühendisliği literatür verilerinden oluşturulan "
    "bütünleşik dijital ikiz, Pareto optimizasyonu ve PID kontrol arayüzü"
)

# Özet Metrikler
col1, col2, col3, col4 = st.columns(4)
col1.metric("Su Arıtımı Verisi", f"{len(water_df)} satır")
col2.metric("Karbon & Enerji Verisi", f"{len(carbon_df)} satır")
col3.metric("Su Pareto Noktası", f"{len(pareto_w)}")
col4.metric("Karbon Pareto Noktası", f"{len(pareto_c)}")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Veri & Korelasyon",
        "🎯 Pareto Optimizasyonu",
        "🎛️ PID Kontrol",
        "🔋 Enerji Tamponu Hesaplayıcı",
    ]
)

with tab1:
    st.subheader("Temizlenmiş Literatür Veri Setleri")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Su Arıtımı (`data_water_treatment.csv`)**")
        if (OUT_DIR / "corr_water.png").exists():
            st.image(str(OUT_DIR / "corr_water.png"), use_container_width=True)
        with st.expander("Tabloyu Görüntüle"):
            st.dataframe(water_df, use_container_width=True)

    with c2:
        st.markdown("**Karbon & Enerji (`data_carbon_energy.csv`)**")
        if (OUT_DIR / "corr_carbon.png").exists():
            st.image(str(OUT_DIR / "corr_carbon.png"), use_container_width=True)
        with st.expander("Tabloyu Görüntüle"):
            st.dataframe(carbon_df, use_container_width=True)

with tab2:
    st.subheader("Çok Amaçlı Pareto Sınırları")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Su Arıtımı: Min. Enerji vs. Maks. Giderim**")
        if (OUT_DIR / "pareto_water.png").exists():
            st.image(str(OUT_DIR / "pareto_water.png"), use_container_width=True)
        if not pareto_w.empty:
            cols_w = [c for c in ["paper_id", "process_family", "ph", "current_density_mA_cm2", "time_min", "sec_kWh_m3", "removal_pct"] if c in pareto_w.columns]
            st.dataframe(pareto_w[cols_w], use_container_width=True)

    with c2:
        st.markdown("**Karbon & Enerji: Min. ESR vs. Maks. Kapasitans**")
        if (OUT_DIR / "pareto_carbon.png").exists():
            st.image(str(OUT_DIR / "pareto_carbon.png"), use_container_width=True)
        if not pareto_c.empty:
            cols_c = [c for c in ["paper_id", "precursor", "activation_temp_C", "surface_area_m2_g", "esr_ohm", "capacitance_F_g"] if c in pareto_c.columns]
            st.dataframe(pareto_c[cols_c], use_container_width=True)

with tab3:
    st.subheader("Elektrokoagülasyon pH PID Kontrol Simülasyonu")
    if (OUT_DIR / "pid_ph_control.png").exists():
        st.image(str(OUT_DIR / "pid_ph_control.png"), use_container_width=True)
    st.info(
        "Optimum hedef değer (Setpoint = 6.45) Camcıoğlu & Özyurt (2024) çalışması "
        "referans alınarak ayarlanmıştır. PID kontrolü elektrokimyasal tepkimenin bazik "
        "yöndeki pH sürüklenmesini bastırarak süreci hedef aralıkta tutar."
    )

with tab4:
    st.subheader("Etkileşimli Süperkapasitör Enerji Tamponu Boyutlandırma")
    default_c = float(pareto_c.iloc[0]["capacitance_F_g"]) if not pareto_c.empty else 55.48

    left, right = st.columns(2)
    with left:
        c_spec = st.number_input("Özgül Kapasitans (F/g)", min_value=1.0, max_value=500.0, value=default_c, step=1.0)
        voltage = st.slider("Çalışma Gerilimi (V)", min_value=0.5, max_value=3.0, value=1.0, step=0.1)
        power_w = st.slider("Anlık Güç Talebi (W)", min_value=1.0, max_value=50.0, value=5.0, step=1.0)
        duration_s = st.slider("Tampon Süresi (saniye)", min_value=10, max_value=300, value=60, step=10)
        dod = st.slider("Kullanılabilir Deşarj Derinliği (DoD)", min_value=0.3, max_value=0.95, value=0.75, step=0.05)

    energy_j = power_w * duration_s / dod
    c_total = 2.0 * energy_j / (voltage ** 2)
    mass_g = c_total / c_spec

    with right:
        st.metric("Gerekli Tampon Enerjisi", f"{energy_j:.1f} J ({energy_j / 3600:.4f} Wh)")
        st.metric("Gerekli Toplam Kapasitans", f"{c_total:.1f} F")
        st.metric("Tahmini Aktif Karbon Kütlesi", f"{mass_g:.2f} g ({mass_g / 1000:.4f} kg)")