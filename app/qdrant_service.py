
from qdrant_client import QdrantClient, models

from app.config import QDRANT_URL, QDRANT_API_KEY

# Local in-memory mode keeps the comparison exercise usable without Docker or
# an account. Set QDRANT_URL to use a persistent/local or hosted Qdrant server.
client = (
    QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)
    if QDRANT_URL
    else QdrantClient(":memory:")
)



def create_collection(
    collection_name,
    dimension,
    distance,
    use_hnsw=True
):

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=dimension,
            distance=distance
        ),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=1 if use_hnsw else 0
        )
    )



def insert_vectors(
    collection_name,
    vectors,
    documents,
    vector_ids,
    batch_size=500
):

    for start in range(0, len(vectors), batch_size):

        batch_vectors = vectors[
            start:start + batch_size
        ]

        points = []

        for i, vector in enumerate(batch_vectors):

            index = start + i

            points.append(
                models.PointStruct(
                    id=index,
                    vector=vector.tolist(),
                    payload={
                        "vector_id": str(vector_ids[index]),
                        "text": str(documents[index])
                    }
                )
            )

        client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True
        )

        print(
            f"Inserted {min(start + batch_size, len(vectors))}"
            f"/{len(vectors)}"
        )


def search_vectors(
    collection_name,
    query_vector,
    k=5,
    exact=True,
    hnsw_ef=128
):

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector.tolist(),
        limit=k,
        with_payload=True,
        search_params=models.SearchParams(
            exact=exact,
            hnsw_ef=hnsw_ef
        )
    )

    return response.points
