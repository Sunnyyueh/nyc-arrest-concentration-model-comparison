import warnings

import geopandas as gpd
import numpy as np
from esda import G_Local
from libpysal.weights import Queen, W
from scipy.spatial.distance import cdist


def build_queen_weights(tracts: gpd.GeoDataFrame) -> W:
    """Create row-standardized Queen weights and connect any geographic islands."""
    ids = tracts["geoid"].astype(str).tolist()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weights = Queen.from_dataframe(tracts, ids=ids, silence_warnings=True)

    if weights.islands:
        projected = tracts.to_crs("EPSG:3857") if tracts.crs.is_geographic else tracts
        centroids = projected.geometry.centroid
        coordinates = np.column_stack([centroids.x, centroids.y])
        distances = cdist(coordinates, coordinates)
        np.fill_diagonal(distances, np.inf)
        id_to_position = {identifier: position for position, identifier in enumerate(ids)}
        neighbors = {identifier: list(values) for identifier, values in weights.neighbors.items()}
        for island in weights.islands:
            position = id_to_position[island]
            nearest = ids[int(np.argmin(distances[position]))]
            neighbors[island].append(nearest)
            if island not in neighbors[nearest]:
                neighbors[nearest].append(island)
        weights = W(neighbors, id_order=ids, silence_warnings=True)

    weights.transform = "R"
    return weights


def compute_local_g(
    tracts: gpd.GeoDataFrame,
    value_column: str = "arrest_count",
    permutations: int = 99,
    seed: int = 42,
) -> gpd.GeoDataFrame:
    weights = build_queen_weights(tracts)
    values = tracts.set_index("geoid").loc[weights.id_order, value_column].to_numpy(float)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Gi\* requested")
        warnings.filterwarnings("ignore", message="The weights matrix is not fully connected")
        statistic = G_Local(
            values,
            weights,
            transform="R",
            permutations=permutations,
            star=True,
            seed=seed,
            n_jobs=1,
            keep_simulations=False,
        )
    zscores = np.nan_to_num(statistic.Zs, nan=0.0, posinf=0.0, neginf=0.0)
    scores = dict(zip(weights.id_order, zscores, strict=True))
    result = tracts.copy()
    result["gi_zscore"] = result["geoid"].map(scores).astype(float)
    result["hotspot_label"] = (result["gi_zscore"] > 1.96).astype(int)
    return result
