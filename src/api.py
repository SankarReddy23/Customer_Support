"""Flask interface for single and batch complaint routing."""
import csv
import io
import json

from flask import Flask, Response, jsonify, request

from .artifacts import active
from .common import initialize
from .predict import predict


def valid(text: object) -> bool:
    """Accept bounded nonblank narratives."""
    return isinstance(text, str) and 0 < len(text.strip()) and len(text) <= 50000


def create_app(bundle: tuple | None = None) -> Flask:
    """Start a worker with an immutable model version and initialized database."""
    model, metadata = active() if bundle is None else bundle
    version = metadata["version"]
    initialize()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

    @app.get("/health")
    def health():
        return jsonify(status="ok", model_version=version)

    @app.post("/predict")
    def single():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not valid(body.get("text")):
            return jsonify(error="Supply JSON with nonblank text up to 50000 characters."), 400
        return jsonify(predict(model, version, [body["text"]])[0])

    @app.post("/batch")
    def batch():
        upload = request.files.get("file")
        if upload is None:
            return jsonify(error="Upload a UTF-8 CSV in multipart field file."), 400
        try:
            reader = csv.DictReader(io.StringIO(upload.read().decode("utf-8-sig")), strict=True)
            if not reader.fieldnames or reader.fieldnames.count("text") != 1:
                raise ValueError("CSV requires one text column.")
            texts = []
            for row in reader:
                if None in row or not valid(row["text"]) or len(texts) >= 1000:
                    raise ValueError("Expected 1–1000 rows of valid text.")
                texts.append(row["text"])
            if not texts:
                raise ValueError("CSV contains no data rows.")
        except (UnicodeError, csv.Error, ValueError) as exc:
            return jsonify(error=str(exc)), 400
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=["category", "confidence", "top_3"])
        writer.writeheader()
        for result in predict(model, version, texts):
            writer.writerow({**result, "top_3": json.dumps(result["top_3"])})
        return Response(out.getvalue(), mimetype="text/csv")

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="Upload must fit within 2 MiB."), 400

    return app
