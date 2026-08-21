"""Output naming and CSV formatting -- the contract with the R clustering stage."""

from __future__ import annotations

import numpy as np
import pytest

from diegest.cli import build_parser, config_from_args
from diegest.dataset import CoinImage
from diegest.pipeline import (
    output_name_for,
    write_distance_csv,
    write_labels_csv,
)


def test_output_name_matches_matlab():
    """lower(strcat(dataset_id, "_(r", rad_cut, "-l", n_landmarks, ")"))."""
    assert output_name_for("nero_reverse_ric55", 150, 300) == "nero_reverse_ric55_(r150-l300)"
    assert output_name_for("Nero Obverse", 150, 300) == "nero_obverse_(r150-l300)"
    assert output_name_for("a/b", 100, 50) == "a-b_(r100-l50)"
    # int2str rounds.
    assert output_name_for("d", 149.6, 50) == "d_(r150-l50)"


def test_distance_csv_has_no_header_and_spells_infinity_out(tmp_path):
    matrix = np.array([[np.inf, 0.5], [np.inf, np.inf]])
    path = tmp_path / "d.csv"
    write_distance_csv(path, matrix)
    lines = path.read_text().splitlines()
    assert lines == ["Inf,0.5", "Inf,Inf"]


def test_distance_csv_uses_fifteen_significant_digits(tmp_path):
    """MATLAB's writematrix default; the reference matrices are written this way."""
    matrix = np.array([[0.276198885289077]])
    path = tmp_path / "d.csv"
    write_distance_csv(path, matrix)
    assert path.read_text().strip() == "0.276198885289077"


def test_distance_csv_roundtrips_through_numpy(tmp_path):
    rng = np.random.default_rng(0)
    matrix = rng.random((6, 6))
    matrix[0, 1] = np.inf
    path = tmp_path / "d.csv"
    write_distance_csv(path, matrix)
    back = np.genfromtxt(path, delimiter=",")
    np.testing.assert_allclose(back, matrix, rtol=1e-14)


def test_labels_csv_columns_and_order(tmp_path):
    images = [
        CoinImage(np.empty((0, 0)), "55;001.jpg", "die_a", 1),
        CoinImage(np.empty((0, 0)), "55;030.jpg", "die_a", 1),
        CoinImage(np.empty((0, 0)), "55;044.jpg", "die_b", 2),
    ]
    path = tmp_path / "labels.csv"
    write_labels_csv(path, images)
    lines = path.read_text().splitlines()
    assert lines[0] == "ImageNumber,Folder,Group,ImageName"
    assert lines[1] == "1,die_a,1,55;001.jpg"
    assert lines[3] == "3,die_b,2,55;044.jpg"


def test_labels_csv_quotes_folders_containing_commas(tmp_path):
    images = [CoinImage(np.empty((0, 0)), "x.jpg", "a,b", 1)]
    path = tmp_path / "labels.csv"
    write_labels_csv(path, images)
    assert path.read_text().splitlines()[1] == '1,"a,b",1,x.jpg'


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def test_cli_reads_the_matlab_environment_variables(monkeypatch):
    monkeypatch.setenv("DIEGEST_DATA_MAT", "/tmp/x.mat")
    monkeypatch.setenv("DIEGEST_DATASET_ID", "my_coins")
    monkeypatch.setenv("DIEGEST_OUTPUT_DIR", "/tmp/out")
    monkeypatch.setenv("DIEGEST_N_LANDMARKS", "300")
    monkeypatch.setenv("DIEGEST_RAD_CUT", "175")
    config = config_from_args(build_parser().parse_args([]))
    assert config.data_mat == "/tmp/x.mat"
    assert config.dataset_id == "my_coins"
    assert config.output_dir == "/tmp/out"
    assert config.n_landmarks == 300
    assert config.rad_cut == 175.0


def test_cli_flags_override_the_environment(monkeypatch):
    monkeypatch.setenv("DIEGEST_DATA_MAT", "/tmp/x.mat")
    monkeypatch.setenv("DIEGEST_N_LANDMARKS", "300")
    config = config_from_args(
        build_parser().parse_args(["--data-mat", "/tmp/y.mat", "--n-landmarks", "160"])
    )
    assert config.data_mat == "/tmp/y.mat"
    assert config.n_landmarks == 160


def test_cli_defaults_match_main_m(monkeypatch):
    monkeypatch.setenv("DIEGEST_DATA_MAT", "/tmp/x.mat")
    monkeypatch.delenv("DIEGEST_N_LANDMARKS", raising=False)
    monkeypatch.delenv("DIEGEST_RAD_CUT", raising=False)
    config = config_from_args(build_parser().parse_args([]))
    assert config.n_landmarks == 50
    assert config.rad_cut == 150.0
    assert config.img_height == 380
    assert (config.tv1, config.clip1, config.tv2) == (0.8, 0.001, 0.7)
    assert config.thresh == 1.3
    assert config.filter_thresh == 0.2
    assert config.length_scale == 5.0
    assert config.c == 15
    assert config.nhd_size == 3.0


def test_cli_ignores_unparseable_environment_values(monkeypatch):
    """main.m uses str2double, which gives NaN and falls back to the default."""
    monkeypatch.setenv("DIEGEST_DATA_MAT", "/tmp/x.mat")
    monkeypatch.setenv("DIEGEST_N_LANDMARKS", "not-a-number")
    config = config_from_args(build_parser().parse_args([]))
    assert config.n_landmarks == 50


def test_cli_requires_an_input(monkeypatch):
    monkeypatch.delenv("DIEGEST_DATA_MAT", raising=False)
    monkeypatch.delenv("DIEGEST_IMAGE_DIR", raising=False)
    with pytest.raises(SystemExit):
        config_from_args(build_parser().parse_args([]))


def test_match_params_use_the_square_image_dimensions():
    """main.m sets img_width = img_height, so the filter is square even though
    the scaled images are not."""
    monkeypatched = config_from_args(
        build_parser().parse_args(["--data-mat", "/tmp/x.mat", "--img-height", "380"])
    )
    params = monkeypatched.match_params()
    assert params.img_width == 380.0
    assert params.img_height == 380.0
