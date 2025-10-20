import os
from argparse import ArgumentParser
from pathlib import Path

import isodate
import pandas as pd
from dotenv import load_dotenv
from qdrant_client import models
from tqdm import tqdm

from rag_app.retriaval import Retreival

load_dotenv()


def _get_parcer() -> ArgumentParser:
    parser = ArgumentParser(description="Ingestion CLI")

    parser.add_argument("file")
    parser.add_argument("-c", "--count")

    return parser


def get_data(file_path, count=None) -> pd.DataFrame:
    print("Reading data ...")
    df = pd.read_parquet(Path(file_path))
    if not count:
        return df

    return df.sample(n=int(count), random_state=42)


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
    parser = _get_parcer()
    call_args = vars(parser.parse_args())

    client = Retreival(
        url=os.getenv("QANDRANT_URL"),
        collection_name=os.getenv("COLLECTION_NAME"),
    )

    client.create_collection()
    processed_data = preprocess(client, get_data(call_args["file"], call_args["count"]))

    print("Starting inserting data ...")
    for _ in tqdm(client.upsert(processed_data), total=len(processed_data) // 10):
        pass

    print("Data inserted!")
