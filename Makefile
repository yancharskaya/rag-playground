install:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

index-faq:
	.venv/bin/python index_faq.py

search:
	.venv/bin/python search.py "$(q)"