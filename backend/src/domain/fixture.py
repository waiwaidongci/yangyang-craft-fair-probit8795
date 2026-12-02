"""Sample observations for the documented workflow."""
import numpy as np


def observation(i, rng):
    age = rng.uniform(0, 29)
    occupancy = rng.uniform(0.1, 1)
    unloading = rng.uniform(15, 90)
    latent = (age - 13) / 5 + (0.6 - occupancy) * 4 + (unloading - 50) / 25
    required = int(latent + rng.normal(0, 0.7) > 0)
    observed = int(i % 6 != 0)
    return {"confirmation_age_days": age, "past_occupancy": occupancy, "unload_minutes": unloading,
            "needs_standby": required if observed else 0, "observed": observed}


def sample_rows():
    rng = np.random.default_rng(760)
    rows = []
    for i in range(180):
        fields = observation(i, rng)
        values = {key: value.item() if isinstance(value, np.generic) else value for key, value in fields.items()}
        rows.append({"id": f"craft-fair-{i + 1:03d}", **values})
    return rows
