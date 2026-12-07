import os
import re

from flask import Flask, jsonify, send_from_directory
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from .config import Config
from .extensions import db


def ensure_database(uri: str) -> None:
    """Create the MySQL database if it does not exist yet (no-op for other databases)."""
    url = make_url(uri)
    if not url.drivername.startswith("mysql"):
        return
    name = url.database or ""
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise RuntimeError(f"Invalid DB_NAME '{name}': use only letters, digits and underscore.")
    engine = create_engine(url.set(database=None))
    try:
        with engine.connect() as conn:
            conn.execute(
                text(
                    f"CREATE DATABASE IF NOT EXISTS `{name}` "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            )
            conn.commit()
    except Exception as exc:
        raise RuntimeError(
            "Could not connect to MySQL. Make sure MySQL is running and DB_HOST / DB_PORT / "
            f"DB_USER / DB_PASSWORD in your .env file are correct.\nOriginal error: {exc}"
        ) from exc
    finally:
        engine.dispose()


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    ensure_database(app.config["SQLALCHEMY_DATABASE_URI"])
    db.init_app(app)

    from .routes import api

    app.register_blueprint(api)

    with app.app_context():
        db.create_all()

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.errorhandler(413)
    def too_large(_e):
        return jsonify({"error": "File too large (max 200 MB)."}), 413

    return app
