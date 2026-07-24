import sys
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

question = sys.argv[1] if len(sys.argv) > 1 else 'когда работает саппорт'

enc = SentenceTransformer('all-MiniLM-L6-v2')
client = QdrantClient('localhost', port=6333)

hits = client.query_points('faq',
    query=enc.encode(question).tolist(), limit=3).points

print(f'вопрос: {question}\n')
for h in hits:
    print(round(h.score, 3), h.payload['text'])

# Ожидаемый вывод:
#   вопрос: когда работает саппорт
#   0.6x  График работы поддержки: ежедневно с 9:00 до 21:00   <- БЕЗ
#   0.2x  Как сменить тарифный план: ...                          общих слов!
