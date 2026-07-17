from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from sceneapi_match.vismatch.colmap_db import (
    image_ids_from_pair_id,
    image_pair_id,
    iter_correspondences,
    read_keypoints,
    write_coordinate_matches,
)
from sceneapi_match.vismatch.engine import PairMatchResult


def test_colmap_pair_id_round_trips() -> None:
    pair_id = image_pair_id(7, 3)
    assert image_ids_from_pair_id(pair_id) == (3, 7)


def test_write_coordinate_matches_populates_keypoints_and_matches_only(colmap_db: Path) -> None:
    points_a = np.asarray([[1, 2], [3, 4]], dtype=np.float32)
    points_b = np.asarray([[5, 6], [7, 8]], dtype=np.float32)
    summary = write_coordinate_matches(
        colmap_db,
        [
            PairMatchResult(
                image_name1="a.jpg",
                image_name2="b.jpg",
                matched_kpts1=points_a,
                matched_kpts2=points_b,
                all_kpts1=points_a,
                all_kpts2=points_b,
            )
        ],
    )

    assert summary.num_pairs == 1
    assert summary.num_matches == 2
    keypoints, descriptors, cols = read_keypoints(colmap_db, 1)
    assert cols == 2
    assert descriptors == b""
    assert keypoints == [[1.0, 2.0], [3.0, 4.0]]

    with sqlite3.connect(colmap_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM keypoints").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0] == 0

    rows = list(iter_correspondences(colmap_db))
    assert len(rows) == 1
    assert rows[0][0:2] == (1, 2)
    assert rows[0][2].tolist() == [[0, 0], [1, 1]]
