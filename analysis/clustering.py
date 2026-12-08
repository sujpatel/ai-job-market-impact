'''
This groups sectors by the shape of their postings over time, without using AI exposure labels.
It standardizes each sector's history, reduces it to 2 dimensions with PCA, then clusters with K-Means.
It reads data/processed/weekly_sectors.csv
It writes outputs/clusters.csv
'''


import sys
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

CANDIDATE_CLUSTER_COUNTS = range(2, 7)
RANDOM_SEED = 0


def build_sector_shapes(weekly_postings):
    postings_by_sector = weekly_postings.pivot(index="sector", columns="date", values="postings")
    sector_means = postings_by_sector.mean(axis=1)
    sector_stds = postings_by_sector.std(axis=1)
    
    return postings_by_sector.sub(sector_means, axis=0).div(sector_stds, axis=0)


def choose_best_cluster_count(pca_coordinates):
    silhouette_by_k = {}
    for cluster_count in CANDIDATE_CLUSTER_COUNTS:
        kmeans = KMeans(n_clusters=cluster_count, n_init=10, random_state=RANDOM_SEED).fit(pca_coordinates)
        silhouette_by_k[cluster_count] = silhouette_score(pca_coordinates, kmeans.labels_)
    best_cluster_count = max(silhouette_by_k, key=silhouette_by_k.get)
    return best_cluster_count, silhouette_by_k


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    weekly_postings = pd.read_csv(config.WEEKLY_POSTINGS_FILE, parse_dates=["date"])

    sector_shapes = build_sector_shapes(weekly_postings)
    
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    pca_coordinates = pca.fit_transform(sector_shapes)

    best_cluster_count, silhouette_by_k = choose_best_cluster_count(pca_coordinates)
    kmeans = KMeans(n_clusters=best_cluster_count, n_init=10, random_state=RANDOM_SEED).fit(pca_coordinates)

    sector_exposure = weekly_postings.drop_duplicates("sector").set_index("sector")[["exposure_score", "exposure"]]
    clusters = pd.DataFrame({
        "sector": sector_shapes.index,
        "pc1": pca_coordinates[:, 0],
        "pc2": pca_coordinates[:, 1],
        "cluster": kmeans.labels_,
    }).join(sector_exposure, on="sector").sort_values(["cluster", "exposure_score"], ascending=[True, False])
    clusters.to_csv(config.OUTPUTS_DIR / "clusters.csv", index=False)

    print(f"PCA variance explained: PC1 {pca.explained_variance_ratio_[0]:.1%}, PC2 {pca.explained_variance_ratio_[1]:.1%}")
    print("Silhouette score by k:", {k: round(score, 3) for k, score in silhouette_by_k.items()})
    print(f"Chosen k = {best_cluster_count}")
    print()
    print(pd.crosstab(clusters["cluster"], clusters["exposure"])[config.EXPOSURE_GROUP_LABELS])
    print()
    print(clusters.groupby("cluster")["exposure_score"].mean().round(3).rename("mean_exposure_score"))
    print()
    
    for cluster_number, cluster_rows in clusters.groupby("cluster"):
        print(f"Cluster {cluster_number}: {', '.join(cluster_rows['sector'])}")


if __name__ == "__main__":
    main()
