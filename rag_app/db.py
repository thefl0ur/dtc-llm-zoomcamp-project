from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from pymongo import MongoClient


@dataclass
class Feedback:
    query: str
    response: str
    positive: int
    context: list[dict]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class DB:
    def __init__(self, url: str):
        self.client = MongoClient(url)
        self.db = self.client.get_default_database()

    def add_feedback(self, query: str, response: str, positive: int, context: list[dict]):
        model = Feedback(
            query=query,
            response=response,
            positive=positive,
            context=context,
        )
        self.db["feedback"].insert_one(asdict(model))
