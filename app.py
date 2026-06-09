"""AResistAI HTTP API and static frontend server."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
VENV_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"
if VENV_PACKAGES.exists():
    sys.path.insert(0, str(VENV_PACKAGES))

import joblib

from ml_features import build_inference_row, normalize_sequence


ARTIFACT_DIR = ROOT / "artifacts"
STATIC_DIR = ROOT / "frontend"
MODEL = joblib.load(ARTIFACT_DIR / "resistance_model.joblib")
METRICS = json.loads((ARTIFACT_DIR / "metrics.json").read_text(encoding="utf-8"))
ANTIBIOTICS = json.loads(
    (ARTIFACT_DIR / "antibiotics.json").read_text(encoding="utf-8")
)
ANTIBIOTIC_MAP = {item["name"]: item for item in ANTIBIOTICS}
HISTORY: list[dict] = []


class AResistHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def send_json(self, payload: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            self.send_json(
                {
                    "status": "ok",
                    "model": METRICS["deployed_model"],
                    "dataset": METRICS["dataset"],
                }
            )
            return
        if path == "/api/metadata":
            self.send_json(
                {
                    "metrics": METRICS,
                    "antibiotics": ANTIBIOTICS,
                    "history": HISTORY[-10:][::-1],
                }
            )
            return
        if path == "/api/history":
            self.send_json({"history": HISTORY[-20:][::-1]})
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/predict":
            self.send_json({"error": "Endpoint not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                raise ValueError("Invalid request size.")
            payload = json.loads(self.rfile.read(length))
            sequence = normalize_sequence(payload.get("sequence", ""))
            antibiotic_name = str(payload.get("antibiotic", "")).strip()
            antibiotic = ANTIBIOTIC_MAP.get(antibiotic_name)
            if not antibiotic:
                raise ValueError("Select a supported antibiotic.")

            features = build_inference_row(sequence, antibiotic)
            probability = float(MODEL.predict_proba(features)[0, 1])
            resistant = probability >= 0.5
            result = {
                "prediction": "Resistant" if resistant else "Susceptible",
                "resistant": resistant,
                "probability": round(probability, 4),
                "confidence": round(max(probability, 1 - probability), 4),
                "antibiotic": antibiotic_name,
                "antibiotic_class": antibiotic["antibiotic_class"],
                "mechanism": antibiotic["mechanism"],
                "sequence_length": len(sequence),
                "model": METRICS["deployed_model"],
                "threshold": 0.5,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            HISTORY.append(result)
            del HISTORY[:-50]
            self.send_json(result)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self.send_json(
                {"error": f"Prediction failed: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def log_message(self, format: str, *args) -> None:
        print(f"[AResistAI] {format % args}")


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    print(f"AResistAI running at http://{host}:{port}")
    ThreadingHTTPServer((host, port), AResistHandler).serve_forever()


if __name__ == "__main__":
    main()
