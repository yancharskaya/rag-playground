from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from sentence_transformers import SentenceTransformer
import logging

logging.basicConfig(
    level=logging.INFO,  # показывать INFO и важнее
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

COLLECTION = 'faq'
MODEL = 'all-MiniLM-L6-v2'       # маленький энкодер, вектор из 384 чисел

# 1. прочитать документы (пропускаем пустые строки и комментарии)
lines = [l.strip() for l in Path('faq.md').read_text().splitlines()
         if l.strip() and not l.startswith('#')]
print(f'документов: {len(lines)}')

# 2. подключиться к базе и создать коллекцию заново
enc = SentenceTransformer(MODEL)
client = QdrantClient('localhost', port=6333)
client.delete_collection(COLLECTION)      # чтобы можно было
client.create_collection(                 #   переиндексировать без ошибок
    COLLECTION,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE))
#   size=384 — размер вектора ИМЕННО этой модели; не совпадёт —
#   Qdrant откажется принимать точки (частая первая ошибка)

# 3. превратить тексты в векторы и залить
client.upsert(COLLECTION, points=[
    PointStruct(id=i,
                vector=enc.encode(text).tolist(),   # текст -> вектор
                payload={'text': text})             # исходный текст рядом,
    for i, text in enumerate(lines)])               #   чтобы было что показать

log.info('готово. загляните в http://localhost:6333/dashboard')
