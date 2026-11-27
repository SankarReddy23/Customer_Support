FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home ticket && chown -R ticket:ticket /app
USER ticket
EXPOSE 8000
CMD ["waitress-serve", "--listen=0.0.0.0:8000", "--call", "src.api:create_app"]
