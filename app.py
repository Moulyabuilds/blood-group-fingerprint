"""Blood Group Detection using Fingerprint - Flask web app.

Run:  python app.py        then open http://127.0.0.1:5000

Settings (environment variables, all optional):
    MODEL_PATH     default blood_resnet.onnx
    CLASSES_PATH   default class_names.json
    DB_PATH        default history.db
    LOW_CONF       default 60   (below this % the result is flagged as unreliable)
    SCAN_TOKEN     secret the scanner bridge must send (required for non-local scanners)
    HOST / PORT    default 127.0.0.1 / 5000
"""
import hmac
import json
import os
import sqlite3
from datetime import datetime, timezone

from flask import Flask, g, jsonify, render_template, request

from predictor import BadImage, ModelError, Predictor

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def create_app(config=None):
    app = Flask(__name__)
    app.config.update(
        MODEL_PATH=os.environ.get("MODEL_PATH", os.path.join(HERE, "blood_resnet.onnx")),
        CLASSES_PATH=os.environ.get("CLASSES_PATH", os.path.join(HERE, "class_names.json")),
        DB_PATH=os.environ.get("DB_PATH", os.path.join(HERE, "history.db")),
        LOW_CONF=float(os.environ.get("LOW_CONF", "60")),
        SCAN_TOKEN=os.environ.get("SCAN_TOKEN", ""),
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
    )
    if config:
        app.config.update(config)

    predictor = Predictor(app.config["MODEL_PATH"], app.config["CLASSES_PATH"])

    # ---------- database (stores results only, never the fingerprint image) ----------
    def get_db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DB_PATH"])
            g.db.row_factory = sqlite3.Row
        return g.db

    @app.teardown_appcontext
    def close_db(_exc):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    con = sqlite3.connect(app.config["DB_PATH"])
    try:
        con.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   created TEXT NOT NULL,
                   source TEXT NOT NULL,
                   label TEXT NOT NULL,
                   confidence REAL NOT NULL,
                   top3 TEXT NOT NULL,
                   low_confidence INTEGER NOT NULL)"""
        )
        con.commit()
    finally:
        con.close()

    def row_to_dict(row):
        return {
            "id": row["id"],
            "created": row["created"],
            "source": row["source"],
            "predicted": row["label"],
            "confidence": row["confidence"],
            "top3": json.loads(row["top3"]),
            "low_confidence": bool(row["low_confidence"]),
        }

    def error(message, status):
        return jsonify({"error": message}), status

    # ---------- pages ----------
    @app.get("/")
    def index():
        return render_template("index.html", low_conf=app.config["LOW_CONF"])

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "classes": predictor.classes})

    # ---------- API ----------
    @app.post("/api/predict")
    def api_predict():
        source = request.form.get("source", "upload")
        if source not in ("upload", "scanner"):
            return error("source must be 'upload' or 'scanner'.", 400)

        if source == "scanner":
            token = app.config["SCAN_TOKEN"]
            if token:
                sent = request.headers.get("X-Scan-Token", "")
                if not hmac.compare_digest(sent, token):
                    return error("Invalid scanner token.", 403)
            elif request.remote_addr not in ("127.0.0.1", "::1"):
                return error("Remote scanners need SCAN_TOKEN to be set.", 403)
        elif request.form.get("consent") != "yes":
            return error("Please confirm you have the owner's consent.", 400)

        file = request.files.get("image")
        if file is None:
            return error("No image was sent (field name: image).", 400)
        data = file.read()
        if not data:
            return error("The image file is empty.", 400)

        try:
            top3 = predictor.predict(data, invert=request.form.get("invert") == "1")
        except BadImage as exc:
            return error(str(exc), 400)

        best = top3[0]
        low = best["probability"] < app.config["LOW_CONF"]
        created = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        db = get_db()
        cur = db.execute(
            "INSERT INTO predictions (created, source, label, confidence, top3, low_confidence)"
            " VALUES (?,?,?,?,?,?)",
            (created, source, best["label"], best["probability"], json.dumps(top3), int(low)),
        )
        db.commit()
        return jsonify(
            {
                "id": cur.lastrowid,
                "created": created,
                "source": source,
                "predicted": best["label"],
                "confidence": best["probability"],
                "top3": top3,
                "low_confidence": low,
            }
        )

    @app.get("/api/history")
    def api_history():
        try:
            limit = max(1, min(int(request.args.get("limit", 20)), 200))
        except ValueError:
            limit = 20
        rows = get_db().execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return jsonify([row_to_dict(r) for r in rows])

    @app.get("/api/latest")
    def api_latest():
        source = request.args.get("source", "scanner")
        row = get_db().execute(
            "SELECT * FROM predictions WHERE source=? ORDER BY id DESC LIMIT 1", (source,)
        ).fetchone()
        return jsonify(row_to_dict(row) if row else {})

    @app.post("/api/history/clear")
    def api_clear():
        db = get_db()
        db.execute("DELETE FROM predictions")
        db.commit()
        return jsonify({"cleared": True})

    @app.errorhandler(413)
    def too_large(_e):
        return error("File is too large (limit 5 MB).", 413)

    return app


if __name__ == "__main__":
    try:
        application = create_app()
    except ModelError as exc:
        raise SystemExit(f"\nCannot start: {exc}\n")

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"Running on http://{host}:{port}   (Ctrl+C to stop)")
    try:
        from waitress import serve

        serve(application, host=host, port=port)
    except ImportError:
        application.run(host=host, port=port)
