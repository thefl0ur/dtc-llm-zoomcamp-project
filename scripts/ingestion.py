import os
import sys
from pathlib import Path

import isodate
import pandas as pd
from dotenv import load_dotenv
from qdrant_client import models
from tqdm import tqdm

from rag_app.retriaval import Retreival

load_dotenv()


def get_data(file_path) -> pd.DataFrame:
    print("Reading data ...")
    df = pd.read_parquet(Path(file_path))
    return df.sample(n=50, random_state=42)


def preprocess(client, data: pd.DataFrame) -> list[models.PointStruct]:
    data_points = []
    for idx, row in tqdm(data.iterrows()):
        vectorized_data = (
            " ".join(
                [
                    row["Name"],
                    row["Description"],
                    row["RecipeCategory"],
                    ""
                    if (len(row["Keywords"]) == 1 and row["Keywords"][0] is None)
                    else " ".join(row["Keywords"].tolist()),
                    " ".join(row["RecipeIngredientParts"].tolist()),
                    " ".join(row["RecipeInstructions"].tolist()),
                ]
            )
            .lower()
            .replace(",.!?1@#$%&", "")
        )
        payload = {
            "Name": row["Name"],
            "Description": row["Description"],
            "RecipeCategory": row["RecipeCategory"],
            "RecipeInstructions": row["RecipeInstructions"].tolist(),
            "Keywords": row["Keywords"].tolist(),
            "RecipeIngredient": list(
                zip(row["RecipeIngredientQuantities"], row["RecipeIngredientParts"])
            ),
            "AggregatedRating": row["AggregatedRating"],
            "TotalTime": isodate.parse_duration(row["TotalTime"]).total_seconds() / 60,
            "Calories": row["Calories"],
            "FatContent": row["FatContent"],
            "SugarContent": row["SugarContent"],
            "ProteinContent": row["ProteinContent"],
        }

        data_points.append(client.create_point(idx, vectorized_data, payload))

    print(len(data_points), "points to be generated")
    return data_points


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Error: No file path provided.")
        sys.exit(1)

    client = Retreival(
        url=os.getenv("QANDRANT_URL"),
        collection_name=os.getenv("COLLECTION_NAME"),
    )

    client.create_collection()
    processed_data = preprocess(client, get_data(sys.argv[1]))

    print("Starting inserting data ...")
    for _ in tqdm(client.upsert(processed_data), total=len(processed_data) // 10):
        pass

    print("Data inserted!")
