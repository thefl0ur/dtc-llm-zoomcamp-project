from qdrant_client import QdrantClient, models

MODEL_NAME = "jinaai/jina-embeddings-v2-small-en"
MODEL_DIM = 512
BATCH_SIZE = 10


class Retreival:
    def __init__(self, url: str, collection_name: str):
        self.client = QdrantClient(url=url)
        self.collection_name = collection_name

    def create_collection(self):
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=MODEL_DIM,
                distance=models.Distance.COSINE,
            ),
        )

    def create_point(
        self, idx: int | str, vectorized_data: str, payload: dict
    ) -> models.PointStruct:
        return models.PointStruct(
            id=idx,
            vector=models.Document(
                text=vectorized_data,
                model=MODEL_NAME,
            ),
            payload=payload,
        )

    def upsert(self, data: models.PointStruct):
        for i in range(0, len(data), BATCH_SIZE):
            batch = data[i : i + BATCH_SIZE]
            result = self._do_upsert(batch)
            yield result

    def _do_upsert(self, points):
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def get_all(self):
        all_points = []
        next_page = None
        while True:
            scroll_result, next_page = self.client.scroll(
                collection_name=self.collection_name,
                offset=next_page,
                limit=1000,
                with_payload=True,
                with_vectors=False,
            )

            all_points.extend(scroll_result)

            if next_page is None:
                break

        return all_points

    def search(self, query: str, limit: int = 3):
        results = list(
            self.client.query_points(
                collection_name=self.collection_name,
                query=models.Document(text=query, model=MODEL_NAME),
                limit=limit,
                with_payload=True,
            )
        )
        return results[0][1]
