python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

pip install -r requirements.txt
cp .env.example .env
# заполнить .env
uvicorn main:app --host 0.0.0.0 --port 8000