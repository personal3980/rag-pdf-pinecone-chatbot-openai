"""Load configuration once, using paths relative to the project root."""
import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    chat_key: str
    embedding_key: str
    pinecone_key: str
    chat_model: str
    embedding_model: str
    dimensions: int
    index_name: str
    index_host: str
    namespace: str
    pdf_directory: Path
    top_k: int
    min_similarity: float


def chat_options(model: str) -> dict[str, str]:
    """Disable reasoning for Luna while preserving other models' defaults."""
    options = {'model': model}
    if model == 'gpt-6-luna':
        options['reasoning_effort'] = 'none'
    return options


def load_settings() -> Settings:
    load_dotenv(ROOT / '.env')
    required = ['OPENAI_CHAT_API_KEY', 'OPENAI_EMBEDDING_API_KEY', 'PINECONE_API_KEY',
                'PINECONE_INDEX_NAME', 'PINECONE_INDEX_HOST']
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise ValueError('Missing .env settings: ' + ', '.join(missing))
    settings = Settings(
        chat_key=os.environ['OPENAI_CHAT_API_KEY'],
        embedding_key=os.environ['OPENAI_EMBEDDING_API_KEY'],
        pinecone_key=os.environ['PINECONE_API_KEY'],
        chat_model=os.getenv('OPENAI_CHAT_MODEL', 'gpt-6-luna'),
        embedding_model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'),
        dimensions=int(os.getenv('OPENAI_EMBEDDING_DIMENSIONS', '1024')),
        index_name=os.environ['PINECONE_INDEX_NAME'],
        index_host=os.environ['PINECONE_INDEX_HOST'],
        namespace=os.getenv('PINECONE_NAMESPACE', 'pdf-qa-v1'),
        pdf_directory=ROOT / os.getenv('PDF_DIRECTORY', 'pdfs'),
        top_k=int(os.getenv('TOP_K', '6')),
        min_similarity=float(os.getenv('MIN_SIMILARITY', '0.25')),
    )
    if settings.dimensions < 1 or not 1 <= settings.top_k <= 20:
        raise ValueError('Dimensions must be positive and TOP_K must be between 1 and 20.')
    if not settings.namespace.strip() or not -1 <= settings.min_similarity <= 1:
        raise ValueError('Use a nonempty namespace and MIN_SIMILARITY between -1 and 1.')
    return settings
