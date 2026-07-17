from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .engine import PairMatchResult

MAX_IMAGE_ID = 2_147_483_647


@dataclass(frozen=True)
class WriteSummary:
    num_pairs: int
    num_matches: int
    num_images: int
    keypoint_rows: int

    def as_dict(self) -> dict[str, int]:
        return {
            "num_pairs": self.num_pairs,
            "num_matches": self.num_matches,
            "num_images": self.num_images,
            "keypoint_rows": self.keypoint_rows,
        }


def image_pair_id(image_id1: int, image_id2: int) -> int:
    if image_id1 == image_id2:
        raise ValueError("COLMAP pair ids require two different image ids")
    if image_id1 > image_id2:
        image_id1, image_id2 = image_id2, image_id1
    return int(image_id1) * MAX_IMAGE_ID + int(image_id2)


def image_ids_from_pair_id(pair_id: int) -> tuple[int, int]:
    image_id2 = int(pair_id) % MAX_IMAGE_ID
    image_id1 = (int(pair_id) - image_id2) // MAX_IMAGE_ID
    return image_id1, image_id2


def read_images(database_path: Path) -> dict[str, int]:
    with sqlite3.connect(database_path) as conn:
        rows = conn.execute("SELECT image_id, name FROM images ORDER BY image_id").fetchall()
    return {str(name): int(image_id) for image_id, name in rows}


def _float_blob(array: np.ndarray) -> bytes:
    return np.ascontiguousarray(array, dtype="<f4").tobytes()


def _uint_blob(array: np.ndarray) -> bytes:
    return np.ascontiguousarray(array, dtype="<u4").tobytes()


def _coord_key(point: np.ndarray, precision: int) -> tuple[float, float]:
    return (round(float(point[0]), precision), round(float(point[1]), precision))


def _ensure_match_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS keypoints("
        "image_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL, "
        "cols INTEGER NOT NULL, data BLOB)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS matches("
        "pair_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL, "
        "cols INTEGER NOT NULL, data BLOB)"
    )


def _existing_image_ids(conn: sqlite3.Connection, table: str, image_ids: set[int]) -> set[int]:
    if not image_ids:
        return set()
    placeholders = ",".join("?" for _ in image_ids)
    rows = conn.execute(
        f"SELECT image_id FROM {table} WHERE image_id IN ({placeholders})",
        sorted(image_ids),
    ).fetchall()
    return {int(row[0]) for row in rows}


def write_coordinate_matches(
    database_path: Path,
    results: list[PairMatchResult],
    *,
    overwrite_existing: bool = True,
    coordinate_precision: int = 3,
) -> WriteSummary:
    database_path = Path(database_path)
    images = read_images(database_path)
    missing = sorted(
        {
            name
            for result in results
            for name in (result.image_name1, result.image_name2)
            if name not in images
        }
    )
    if missing:
        raise ValueError(f"match references image(s) missing from database: {', '.join(missing)}")

    coords: dict[int, dict[tuple[float, float], np.ndarray]] = {}
    for result in results:
        image_id1 = images[result.image_name1]
        image_id2 = images[result.image_name2]
        for image_id, points in (
            (image_id1, result.matched_kpts1),
            (image_id2, result.matched_kpts2),
        ):
            bucket = coords.setdefault(image_id, {})
            for point in points:
                bucket.setdefault(_coord_key(point, coordinate_precision), np.asarray(point))

    keypoint_arrays: dict[int, np.ndarray] = {}
    keypoint_index: dict[int, dict[tuple[float, float], int]] = {}
    for image_id, bucket in coords.items():
        keys = sorted(bucket)
        array = np.asarray([bucket[key] for key in keys], dtype=np.float32).reshape((-1, 2))
        keypoint_arrays[image_id] = array
        keypoint_index[image_id] = {key: index for index, key in enumerate(keys)}

    with sqlite3.connect(database_path) as conn:
        _ensure_match_tables(conn)
        touched = set(keypoint_arrays)
        if not overwrite_existing:
            existing = _existing_image_ids(conn, "keypoints", touched)
            if existing:
                raise ValueError(
                    "keypoints already exist for image id(s): "
                    + ", ".join(str(image_id) for image_id in sorted(existing))
                )
        conn.execute("BEGIN IMMEDIATE")
        try:
            for image_id, keypoints in sorted(keypoint_arrays.items()):
                conn.execute(
                    "INSERT OR REPLACE INTO keypoints(image_id, rows, cols, data) "
                    "VALUES (?, ?, ?, ?)",
                    (image_id, int(keypoints.shape[0]), 2, _float_blob(keypoints)),
                )

            total_matches = 0
            for result in results:
                image_id1 = images[result.image_name1]
                image_id2 = images[result.image_name2]
                matches: list[tuple[int, int]] = []
                for point1, point2 in zip(result.matched_kpts1, result.matched_kpts2, strict=True):
                    idx1 = keypoint_index[image_id1][_coord_key(point1, coordinate_precision)]
                    idx2 = keypoint_index[image_id2][_coord_key(point2, coordinate_precision)]
                    if image_id1 < image_id2:
                        matches.append((idx1, idx2))
                    else:
                        matches.append((idx2, idx1))
                match_array = np.asarray(matches, dtype=np.uint32).reshape((-1, 2))
                pair_id = image_pair_id(image_id1, image_id2)
                if not overwrite_existing:
                    row = conn.execute(
                        "SELECT 1 FROM matches WHERE pair_id = ? LIMIT 1", (pair_id,)
                    ).fetchone()
                    if row is not None:
                        raise ValueError(f"matches already exist for pair_id {pair_id}")
                conn.execute(
                    "INSERT OR REPLACE INTO matches(pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
                    (pair_id, int(match_array.shape[0]), 2, _uint_blob(match_array)),
                )
                total_matches += int(match_array.shape[0])
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    return WriteSummary(
        num_pairs=len(results),
        num_matches=total_matches,
        num_images=len(keypoint_arrays),
        keypoint_rows=sum(int(array.shape[0]) for array in keypoint_arrays.values()),
    )


def read_keypoints(database_path: Path, image_id: int) -> tuple[list[list[float]], bytes, int]:
    with sqlite3.connect(database_path) as conn:
        row = conn.execute(
            "SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (int(image_id),)
        ).fetchone()
    if row is None:
        return [], b"", 2
    rows, cols, data = int(row[0]), int(row[1]), row[2] or b""
    array = np.frombuffer(data, dtype="<f4").reshape((rows, cols))
    return array[:, :2].astype(float).tolist(), b"", cols


def iter_correspondences(database_path: Path) -> Iterator[tuple[int, int, np.ndarray]]:
    with sqlite3.connect(database_path) as conn:
        rows = conn.execute(
            "SELECT pair_id, rows, cols, data FROM matches ORDER BY pair_id"
        ).fetchall()
    for pair_id, num_rows, cols, data in rows:
        if int(num_rows) <= 0:
            continue
        matches = np.frombuffer(data or b"", dtype="<u4").reshape((int(num_rows), int(cols)))
        image_id1, image_id2 = image_ids_from_pair_id(int(pair_id))
        yield image_id1, image_id2, matches[:, :2]


__all__ = [
    "MAX_IMAGE_ID",
    "WriteSummary",
    "image_ids_from_pair_id",
    "image_pair_id",
    "iter_correspondences",
    "read_images",
    "read_keypoints",
    "write_coordinate_matches",
]
