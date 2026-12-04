"""Small official-SDK wrappers for OpenAI and Pinecone's document API."""
from types import SimpleNamespace
from openai import OpenAI
from pinecone import Pinecone, DenseVectorQuery
from src.config import Settings


class Services:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.chat = OpenAI(api_key=settings.chat_key, timeout=90, max_retries=3)
        self.embedding = OpenAI(api_key=settings.embedding_key, timeout=60, max_retries=3)
        self.pc = Pinecone(api_key=settings.pinecone_key)
        self.index = self.pc.index(host=settings.index_host)

    def validate_index(self):
        description = self.pc.indexes.describe(self.settings.index_name)
        clean_host = lambda host: host.removeprefix('https://').rstrip('/')
        if clean_host(description.host) != clean_host(self.settings.index_host):
            raise ValueError('Pinecone index name and host do not match.')
        fields = description.to_dict().get('schema', {}).get('fields', {})
        field = fields.get('embedding', {})
        if field.get('type') != 'dense_vector':
            raise ValueError('Use a document index with a dense_vector field named embedding; '
                             'integrated embedding indexes cannot store these OpenAI vectors.')
        if field.get('dimension') != self.settings.dimensions:
            raise ValueError('Index embedding dimension must match OPENAI_EMBEDDING_DIMENSIONS.')
        if field.get('metric') != 'cosine':
            raise ValueError('Use cosine metric for the embedding field.')

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.embedding.embeddings.create(
            model=self.settings.embedding_model, input=texts,
            dimensions=self.settings.dimensions,
        )
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def upsert(self, records):
        documents = [{'_id': record['id'], 'embedding': record['values'],
                      **record['metadata']} for record in records]
        self.index.documents.upsert(namespace=self.settings.namespace, documents=documents)

    def search(self, vector):
        result = self.index.documents.search(
            namespace=self.settings.namespace,
            score_by=[DenseVectorQuery(field='embedding', values=vector)],
            top_k=self.settings.top_k,
            include_fields=['source', 'page', 'text'],
            filter={'embedding_model': {'$eq': self.settings.embedding_model}},
        )
        # Normalize SDK documents so retrieval stays simple and easy to test.
        return [SimpleNamespace(score=doc.score, metadata=doc.to_dict()) for doc in result.matches]
