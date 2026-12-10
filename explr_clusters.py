"""Exercise F: what are the clusters?"""

import matplotlib.pyplot as plt
import mlflow
import pandas as pd

from energy_pipeline import features
from energy_pipeline.train import CLUSTERING_NAME, TRACKING_URI, load_hourly

# Paste the run ID of kmeans_k4 from the MLflow interface
RUN_ID = "paste_the_run_id_here"

mlflow.set_tracking_uri(TRACKING_URI)
profiles = features.daily_profiles(load_hourly())
dates = pd.to_datetime(profiles.index)


def describe(model_uri: str, title: str) -> None:
    """Print the crosstabs and plot the mean profile of each cluster."""
    model = mlflow.sklearn.load_model(model_uri)
    labels = pd.Series(model.predict(profiles), index=dates, name="cluster")
    day_type = pd.Series(
        ["weekend" if d >= 5 else "weekday" for d in dates.dayofweek],
        index=dates,
        name="day type",
    )

    print(f"\n=== {title} ===")
    print(labels.value_counts().sort_index())
    print(pd.crosstab(dates.month, labels.values, rownames=["month"], colnames=["cluster"]))
    print(pd.crosstab(day_type, labels))

    means = profiles.groupby(labels.values).mean()
    means.columns = range(24)
    ax = means.T.plot(figsize=(9, 5))
    ax.set(title=title, xlabel="local hour", ylabel="consumption / daily mean")
    ax.legend(title="cluster")
    plt.tight_layout()
    plt.savefig(f"clusters_{title}.png", dpi=150)
    plt.close()


describe(f"models:/{CLUSTERING_NAME}/latest", "registered")
describe(f"runs:/{RUN_ID}/model", "k4")
