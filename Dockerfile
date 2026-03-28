FROM python:3.10-slim

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir -r requirements.txt

RUN chmod +x /app/start.sh

ENV PORT=7860

EXPOSE 7860
EXPOSE 8000

CMD ["/app/start.sh"]
