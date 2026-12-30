from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)


def simulate_ph_pid(
    t_end_min: float = 45.0,
    dt: float = 0.1,
    setpoint: float = 6.45,
    ph_init: float = 5.20,
    kp: float = 1.6,
    ki: float = 0.25,
    kd: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Basit 1. derece pH dinamigi uzerinde PID kontrollu vs kontrolsuz tepkiyi simule eder."""
    t = np.arange(0, t_end_min + dt, dt)
    n = len(t)

    # Kontrolsuz (surec boyunca pH'in bazik yone suruklendigi acik cevrim senaryo)
    ph_uncontrolled = np.zeros(n)
    ph_uncontrolled[0] = ph_init

    # PID kontrollu
    ph_pid = np.zeros(n)
    ph_pid[0] = ph_init
    integral = 0.0
    prev_err = 0.0
    tau = 6.0  # zaman sabiti (dk)

    for i in range(1, n):
        # Elektrokimyasal surecin dogal pH yukselme egilimi (bozucu etki)
        drift = 0.09 if t[i] < 25 else 0.03

        # Kontrolsuz
        ph_uncontrolled[i] = np.clip(ph_uncontrolled[i - 1] + drift * dt, 2.0, 12.0)

        # PID kontrol
        err = setpoint - ph_pid[i - 1]
        integral += err * dt
        deriv = (err - prev_err) / dt
        u = kp * err + ki * integral + kd * deriv
        prev_err = err

        # Asit/baz dozaj hizi ile sinirlandirilmis kontrol etkisi
        u = np.clip(u, -2.5, 2.5)
        dph = (u / tau) + drift
        ph_pid[i] = np.clip(ph_pid[i - 1] + dph * dt, 2.0, 12.0)

    return t, ph_uncontrolled, ph_pid


def size_supercapacitor_buffer(
    c_spec_f_g: float = 55.48,
    voltage_v: float = 1.0,
    power_demand_w: float = 5.0,
    pulse_duration_s: float = 60.0,
    usable_dod: float = 0.75,
) -> dict[str, float]:
    """Anlik guc tamponu icin gereken superkapasitor enerjisi ve elektrot kutlesini hesaplar."""
    energy_needed_j = power_demand_w * pulse_duration_s / usable_dod
    # E = 0.5 * C * V^2 -> C_total = 2 * E / V^2
    c_total_f = 2.0 * energy_needed_j / (voltage_v ** 2)
    # 2E simetrik hucrede aktif madde kutlesi (yaklasik 1 / c_spec)
    electrode_mass_g = c_total_f / c_spec_f_g
    electrode_mass_kg = electrode_mass_g / 1000.0
    return {
        "energy_needed_j": energy_needed_j,
        "energy_needed_wh": energy_needed_j / 3600.0,
        "c_total_f": c_total_f,
        "electrode_mass_g": electrode_mass_g,
        "electrode_mass_kg": electrode_mass_kg,
    }


def main() -> None:
    # 1) PID pH Kontrol Simulasyonu (Camcioglu2024_PID optimum pH = 6.45)
    t, ph_unctrl, ph_pid = simulate_ph_pid(t_end_min=45.0, setpoint=6.45, ph_init=5.20)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(t, ph_unctrl, label="Kontrolsüz pH (Açık Çevrim)", linestyle="--", color="#dc2626", linewidth=2)
    ax.plot(t, ph_pid, label="PID Kontrollü pH", color="#2563eb", linewidth=2.2)
    ax.axhline(6.45, color="#16a34a", linestyle=":", linewidth=1.6, label="Hedef (Setpoint = 6.45)")

    ax.set_xlabel("İşlem Süresi (dk)", fontsize=10)
    ax.set_ylabel("Çözelti pH", fontsize=10)
    ax.set_title("Elektrokoagülasyon Reaktörü pH Kontrol Simülasyonu (PID vs. Kontrolsüz)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(4.5, 9.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pid_ph_control.png", dpi=200)
    plt.close(fig)

    # Hata metrikleri
    mae_unctrl = float(np.mean(np.abs(ph_unctrl - 6.45)))
    mae_pid = float(np.mean(np.abs(ph_pid - 6.45)))

    print("\n=== PID KONTROL SIMULASYONU (Hedef pH = 6.45) ===")
    print(f"  Kontrolsuz Ortalama Sapma (MAE): {mae_unctrl:.3f} pH birimi")
    print(f"  PID Kontrollu Ortalama Sapma   : {mae_pid:.3f} pH birimi")
    print(f"  Sapma Azaltma Orani            : %{(1 - mae_pid / mae_unctrl) * 100:.1f}")

    # 2) Superkapasitor Enerji Tamponu Boyutlandirmasi (Pareto 2E en iyi noktasi)
    pareto_c_path = OUT_DIR / "pareto_carbon.csv"
    c_spec = 55.48
    esr = 0.18
    if pareto_c_path.exists():
        pc = pd.read_csv(pareto_c_path)
        if not pc.empty:
            c_spec = float(pc.iloc[0]["capacitance_F_g"])
            esr = float(pc.iloc[0]["esr_ohm"])

    res = size_supercapacitor_buffer(
        c_spec_f_g=c_spec,
        voltage_v=1.0,
        power_demand_w=5.0,
        pulse_duration_s=60.0,
        usable_dod=0.75,
    )

    print("\n=== SUPERKAPASITOR ENERJI TAMPONU BOYUTLANDIRMASI (5 W x 60 sn) ===")
    print(f"  Secilen Malzeme Kapasitansi (2E): {c_spec:.2f} F/g | ESR: {esr:.2f} ohm")
    print(f"  Gerekli Tampon Enerjisi         : {res['energy_needed_j']:.1f} J ({res['energy_needed_wh']:.4f} Wh)")
    print(f"  Gerekli Toplam Kapasitans       : {res['c_total_f']:.1f} F")
    print(f"  Tahmini Aktif Karbon Kutlesi    : {res['electrode_mass_g']:.2f} g ({res['electrode_mass_kg']:.4f} kg)")
    print("\n[TAMAM] Grafik 'outputs/pid_ph_control.png' olarak kaydedildi.")


if __name__ == "__main__":
    main()