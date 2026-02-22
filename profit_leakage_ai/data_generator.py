import pandas as pd
import numpy as np

np.random.seed(42)

NUM_MACHINES = 5
DAYS = 60
HOURS = DAYS * 24

def generate_data():
    timestamps = pd.date_range(end=pd.Timestamp.now(), periods=HOURS, freq="H")

    all_data = []

    for machine_id in range(1, NUM_MACHINES + 1):

        base_energy = np.random.uniform(45, 70)
        base_utilization = np.random.uniform(60, 90)
        revenue_per_hour = np.random.uniform(4000, 8000)
        cost_per_kwh = np.random.uniform(6, 10)

        aging_factor = np.linspace(0, np.random.uniform(3, 8), HOURS)

        for i, ts in enumerate(timestamps):

            hour = ts.hour

            # Shift effect (lower efficiency at night)
            if 0 <= hour <= 6:
                shift_multiplier = 1.1
            else:
                shift_multiplier = 1.0

            energy = (
                base_energy
                + aging_factor[i]
                + np.random.normal(0, 4)
            ) * shift_multiplier

            utilization = base_utilization + np.random.normal(0, 10)

            # Downtime bursts
            downtime_flag = np.random.choice([0, 1], p=[0.94, 0.06])

            # Inject random energy spike anomalies
            if np.random.rand() < 0.02:
                energy *= np.random.uniform(1.4, 1.8)

            # Inject missing data randomly
            if np.random.rand() < 0.01:
                energy = np.nan

            all_data.append([
                ts,
                f"M{machine_id}",
                max(0, energy) if not np.isnan(energy) else np.nan,
                max(0, min(utilization, 100)),
                downtime_flag,
                revenue_per_hour,
                cost_per_kwh
            ])

    df = pd.DataFrame(all_data, columns=[
        "timestamp",
        "machine_id",
        "energy_kwh",
        "utilization_percent",
        "downtime_flag",
        "revenue_per_hour",
        "cost_per_kwh"
    ])

    return df


if __name__ == "__main__":
    df = generate_data()
    df.to_csv("synthetic_factory_data.csv", index=False)
    print("Synthetic data generated: synthetic_factory_data.csv")