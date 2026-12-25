"""Create a synthetic intern dataset (no real intern records were provided).

Features describe the FIRST 4 WEEKS; the target is the score at the END of the
internship. That way the model gives an early warning.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1000

# Hidden traits: they drive behaviour, but the model never sees them
skill = rng.normal(0, 1, N)
motivation = rng.normal(0, 1, N)

df = pd.DataFrame(
    {
        "intern_id": np.arange(1, N + 1),
        # typical value + effect of traits + random noise
        "attendance_rate": np.clip(85 + 8 * motivation + rng.normal(0, 5, N), 40, 100),
        "task_completion_rate": np.clip(
            75 + 9 * motivation + 7 * skill + rng.normal(0, 7, N), 20, 100
        ),
        "avg_completion_days": np.clip(
            4 - 0.8 * skill - 0.3 * motivation + rng.normal(0, 0.6, N), 0.5, 10
        ),
        "avg_feedback_rating": np.clip(
            3.5 + 0.45 * skill + 0.2 * motivation + rng.normal(0, 0.35, N), 1, 5
        ),
    }
)

df["final_score"] = np.clip(
    65 + 9 * skill + 7 * motivation + rng.normal(0, 5, N), 0, 100
)

# Real data has gaps, so add some: about 3% of feedback ratings are missing
df.loc[rng.random(N) < 0.03, "avg_feedback_rating"] = np.nan

df.round(2).to_csv("interns.csv", index=False)
print(f"Saved interns.csv with {N} rows")
