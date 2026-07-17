from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def image_root(tmp_path: Path) -> Path:
    root = tmp_path / "images"
    root.mkdir()
    for name, color in (
        ("a.jpg", (255, 0, 0)),
        ("b.jpg", (0, 255, 0)),
        ("c.jpg", (0, 0, 255)),
    ):
        Image.new("RGB", (100, 80), color=color).save(root / name)
    return root


@pytest.fixture
def colmap_db(tmp_path: Path) -> Path:
    path = tmp_path / "database.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE cameras(
                camera_id INTEGER PRIMARY KEY NOT NULL,
                model INTEGER NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                params BLOB,
                prior_focal_length INTEGER NOT NULL
            );
            CREATE TABLE images(
                image_id INTEGER PRIMARY KEY NOT NULL,
                name TEXT NOT NULL UNIQUE,
                camera_id INTEGER NOT NULL
            );
            CREATE TABLE keypoints(
                image_id INTEGER PRIMARY KEY NOT NULL,
                rows INTEGER NOT NULL,
                cols INTEGER NOT NULL,
                data BLOB
            );
            CREATE TABLE matches(
                pair_id INTEGER PRIMARY KEY NOT NULL,
                rows INTEGER NOT NULL,
                cols INTEGER NOT NULL,
                data BLOB
            );
            CREATE TABLE two_view_geometries(
                pair_id INTEGER PRIMARY KEY NOT NULL,
                rows INTEGER NOT NULL,
                cols INTEGER NOT NULL,
                data BLOB,
                config INTEGER,
                F BLOB,
                E BLOB,
                H BLOB,
                qvec BLOB,
                tvec BLOB
            );
            """
        )
        conn.execute(
            "INSERT INTO cameras(camera_id, model, width, height, params, prior_focal_length) "
            "VALUES (1, 1, 100, 80, ?, 0)",
            (b"",),
        )
        for image_id, name in enumerate(("a.jpg", "b.jpg", "c.jpg"), start=1):
            conn.execute(
                "INSERT INTO images(image_id, name, camera_id) VALUES (?, ?, 1)",
                (image_id, name),
            )
    return path
