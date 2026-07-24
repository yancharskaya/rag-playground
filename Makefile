install:
	python3.10 -m venv .venv
	.venv/bin/pip install -r requirements.txt

index-faq:
	.venv/bin/python rag/index_faq.py

search:
	.venv/bin/python rag/search.py "$(q)"

agent:
	.venv/bin/python agents/agent.py