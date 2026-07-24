import ollama
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

MODEL = 'qwen3:4b'

enc = SentenceTransformer('all-MiniLM-L6-v2')
qdr = QdrantClient('localhost', port=6333)

def get_weather(city: str) -> str:        # 1. ОБЫЧНАЯ python-функция
    return f'В городе {city}: +18, облачно'   # (заглушка вместо API)

def search_faq(query: str) -> str:
    hits = qdr.query_points('faq',
        query=enc.encode(query).tolist(), limit=3).points
    return '\n'.join(h.payload['text'] for h in hits)

tools = [{                                # 2. СХЕМА этой функции
  'type': 'function',
  'function': {
    'name': 'get_weather',
    'description': 'Текущая погода в городе. Используй, когда '
                   'спрашивают про погоду, температуру, осадки.',
    'parameters': {
      'type': 'object',
      'properties': {'city': {'type': 'string',
                              'description': 'Название города'}},
      'required': ['city'],
    },
  },
},
{'type': 'function', 'function': {   # и схему — в список
  'name': 'search_faq',
  'description': 'Поиск по базе знаний поддержки. Используй, когда '
                 'вопрос про тарифы, возвраты, доставку, график работы.',
  'parameters': {'type': 'object',
                 'properties': {'query': {'type': 'string'}},
                 'required': ['query']}}}]

TOOLBOX = {'get_weather': get_weather, 'search_faq': search_faq }

def run_agent(question: str, max_steps: int = 5) -> str:
    messages = [{'role': 'user', 'content': question}]
    for step in range(max_steps):         # предохранитель от зацикливания
        resp = ollama.chat(model=MODEL, messages=messages, tools=tools)
        messages.append(resp.message)
        calls = resp.message.tool_calls
        if not calls:                     # заявок нет -> финальный ответ
            return resp.message.content
        for call in calls:
            fn = TOOLBOX[call.function.name]
            print(f'  [шаг {step}] вызываю {call.function.name}',
                  call.function.arguments)          # трассировка!
            messages.append({'role': 'tool',
                             'tool_name': call.function.name,
                             'content': fn(**call.function.arguments)})
    return 'Не уложился в лимит шагов'

print(run_agent('Какая погода в Минске?'))
print(run_agent('когда работает саппорт?'))
print(run_agent('сколько будет 2+2'))
