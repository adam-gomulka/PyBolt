import json
import os

import numpy as np
import pytest

from PyBolt import axion_grid


def _write_and_report(path, index):
    """Write to a shared path from a pool worker; return the error, if any.

    Module level so the spawn start method can pickle it.
    """
    from PyBolt import axion_grid as grid

    try:
        grid.atomic_write_text(path, "written by {}\n".format(index))
    except Exception as error:  # pragma: no cover - only on regression
        return repr(error)
    return None


def test_f_grid_is_logarithmic_and_ascending():
    grid = axion_grid.f_grid(1e7, 1e9, 3)
    assert np.allclose(grid, [1e7, 1e8, 1e9])


def test_f_grid_index_is_stable_across_calls():
    """Two processes computing the same grid must agree exactly, not approximately."""
    first = axion_grid.f_grid(1e7, 1e9, 200)
    second = axion_grid.f_grid(1e7, 1e9, 200)
    assert np.array_equal(first, second)


def test_part_filename_is_zero_padded_to_five_digits():
    assert axion_grid.part_filename(0) == "f_00000.dat"
    assert axion_grid.part_filename(137) == "f_00137.dat"


def test_part_filenames_sort_lexically_in_numeric_order():
    names = [axion_grid.part_filename(index) for index in (2, 10, 1, 100)]
    assert sorted(names) == [axion_grid.part_filename(index) for index in (1, 2, 10, 100)]


def test_fail_filename_matches_part_index():
    assert axion_grid.fail_filename(137) == "f_00137.fail"


def test_parse_part_index_round_trips():
    assert axion_grid.parse_part_index(axion_grid.part_filename(137)) == 137


def test_parse_part_index_accepts_a_full_path():
    path = os.path.join("some", "parts", "f_00042.dat")
    assert axion_grid.parse_part_index(path) == 42


@pytest.mark.parametrize(
    "name", ["meta.json", "f_00137.fail", "f_abc.dat", "notes.dat", "f_.dat"]
)
def test_parse_part_index_rejects_non_parts(name):
    assert axion_grid.parse_part_index(name) is None


def test_format_row_matches_the_frozen_output_format():
    row = axion_grid.format_row(1.0e6, [8.57605e-14, 4.03048e-03])
    assert row == "1.00000e+06,8.57605e-14,4.03048e-03\n"


def test_format_row_accepts_a_numpy_array():
    row = axion_grid.format_row(1.0e6, np.array([1.5e-3, 2.5e-3]))
    assert row == "1.00000e+06,1.50000e-03,2.50000e-03\n"


def test_read_row_returns_the_single_line_without_newline(tmp_path):
    path = tmp_path / "f_00000.dat"
    path.write_text("1.00000e+06,1.50000e-03\n")
    assert axion_grid.read_row(str(path)) == "1.00000e+06,1.50000e-03"


def test_read_row_rejects_a_file_with_two_rows(tmp_path):
    path = tmp_path / "f_00000.dat"
    path.write_text("1.0e+06,1.5e-03\n2.0e+06,2.5e-03\n")
    with pytest.raises(ValueError):
        axion_grid.read_row(str(path))


def test_read_row_rejects_an_empty_file(tmp_path):
    path = tmp_path / "f_00000.dat"
    path.write_text("")
    with pytest.raises(ValueError):
        axion_grid.read_row(str(path))


def test_row_f_a_and_row_width():
    line = "1.00000e+06,1.50000e-03,2.50000e-03"
    assert axion_grid.row_f_a(line) == pytest.approx(1.0e6)
    assert axion_grid.row_width(line) == 3


def test_atomic_write_creates_the_directory_and_leaves_no_temp_file(tmp_path):
    path = tmp_path / "nested" / "dir" / "out.dat"
    axion_grid.atomic_write_text(str(path), "hello\n")
    assert path.read_text() == "hello\n"
    assert sorted(os.listdir(path.parent)) == ["out.dat"]


def test_concurrent_writers_of_one_path_do_not_destroy_each_other(tmp_path):
    """Array tasks all write meta.json into a shared parts directory at once.

    A fixed temp name made the first rename move the shared staging file away,
    so every other writer's os.replace failed with ENOENT.
    """
    import multiprocessing

    path = str(tmp_path / "meta.json")
    context = multiprocessing.get_context("spawn")

    with context.Pool(4) as pool:
        errors = pool.starmap(_write_and_report, [(path, i) for i in range(8)])

    assert errors == [None] * 8, "a concurrent writer failed: {}".format(errors)
    assert os.path.isfile(path)
    assert sorted(os.listdir(str(tmp_path))) == ["meta.json"], "temp file left behind"


def test_atomic_write_leaves_no_temp_file_when_the_write_fails(tmp_path):
    """An interrupted task must not litter the parts directory with staging files."""
    with pytest.raises(TypeError):
        axion_grid.atomic_write_text(str(tmp_path / "out.dat"), 123)

    assert os.listdir(str(tmp_path)) == []


def test_atomic_write_overwrites_an_existing_file(tmp_path):
    path = tmp_path / "out.dat"
    axion_grid.atomic_write_text(str(path), "first\n")
    axion_grid.atomic_write_text(str(path), "second\n")
    assert path.read_text() == "second\n"


def test_write_meta_if_absent_writes_once_and_reports_it(tmp_path):
    meta = {"f_num": 200, "N_q": 100}
    assert axion_grid.write_meta_if_absent(str(tmp_path), meta) is True
    assert axion_grid.read_meta(str(tmp_path)) == meta


def test_write_meta_if_absent_does_not_overwrite(tmp_path):
    axion_grid.write_meta_if_absent(str(tmp_path), {"f_num": 200})
    assert axion_grid.write_meta_if_absent(str(tmp_path), {"f_num": 999}) is False
    assert axion_grid.read_meta(str(tmp_path))["f_num"] == 200


def test_write_meta_if_absent_creates_the_parts_directory(tmp_path):
    parts_dir = tmp_path / "does" / "not" / "exist"
    axion_grid.write_meta_if_absent(str(parts_dir), {"f_num": 1})
    assert (parts_dir / "meta.json").is_file()


def test_read_meta_raises_when_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        axion_grid.read_meta(str(tmp_path))


def test_format_grid_is_one_row_with_no_leading_value():
    assert axion_grid.format_grid([0.01, 1.5, 20.0]) == \
        "1.00000e-02,1.50000e+00,2.00000e+01\n"


def test_write_q_grid_if_absent_writes_once(tmp_path):
    assert axion_grid.write_q_grid_if_absent(str(tmp_path), [0.01, 20.0]) is True
    assert axion_grid.write_q_grid_if_absent(str(tmp_path), [9.0, 9.0]) is False
    assert axion_grid.read_q_grid_text(str(tmp_path)) == "1.00000e-02,2.00000e+01\n"


def test_read_q_grid_text_is_none_when_absent(tmp_path):
    assert axion_grid.read_q_grid_text(str(tmp_path)) is None


def test_format_q_header_is_a_comment_line():
    assert axion_grid.format_q_header([0.01, 20.0]) == "# q,1.00000e-02,2.00000e+01\n"


def test_read_q_grid_from_file_round_trips_a_realistic_grid(tmp_path):
    values = np.linspace(1e-2, 20.0, 250)
    path = tmp_path / "fa_1000.dat"
    path.write_text(
        axion_grid.HEADER
        + axion_grid.format_q_header(values)
        + axion_grid.format_row(1e7, np.zeros(250))
    )

    recovered = axion_grid.read_q_grid_from_file(str(path))
    assert len(recovered) == 250
    assert np.allclose(recovered, values, rtol=1e-5)


def test_read_q_grid_from_file_is_none_without_a_q_line(tmp_path):
    path = tmp_path / "Y_1000.dat"
    path.write_text(axion_grid.HEADER_NUMBER_DENSITY + "1.00000e+07,3.25000e-09\n")
    assert axion_grid.read_q_grid_from_file(str(path)) is None


def test_comment_prefixed_headers_are_skippable_by_standard_readers(tmp_path):
    """np.loadtxt(comments='#') must reach the data whatever the header count."""
    path = tmp_path / "fa_1000.dat"
    path.write_text(
        axion_grid.HEADER
        + axion_grid.format_q_header([0.01, 20.0])
        + axion_grid.format_row(1e7, [1.5e-3, 2.5e-3])
        + axion_grid.format_row(1e8, [3.5e-3, 4.5e-3])
    )

    data = np.loadtxt(str(path), delimiter=",", comments="#")
    assert data.shape == (2, 3)
    assert data[0][0] == pytest.approx(1e7)


def test_read_run_returns_meta_data_and_the_q_grid(tmp_path):
    """Saves re-deriving q by hand in a notebook."""
    run_dir = tmp_path / "muon_r1000"
    run_dir.mkdir()
    q = np.array([0.01, 4.008, 8.006])
    (run_dir / "fa.dat").write_text(
        axion_grid.HEADER
        + axion_grid.format_q_header(q) + "\n"
        + "1.00000e+08,1.0,2.0,3.0\n"
        + "2.00000e+08,4.0,5.0,6.0\n"
    )
    (run_dir / "meta.json").write_text(json.dumps({"lepton": "muon", "mode": "fbe"}))

    meta, f_a, f, q_read = axion_grid.read_run(str(run_dir))

    assert meta["lepton"] == "muon"
    np.testing.assert_allclose(f_a, [1e8, 2e8])
    np.testing.assert_allclose(f, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_allclose(q_read, q)


def test_read_run_agrees_with_a_plain_loadtxt(tmp_path):
    """Existing notebook code must keep working on the same files.

    ``raw`` is pinned to literal numbers written independently of read_run's own
    column arithmetic, so this can actually fail if the header (HEADER plus the
    ``# q,...`` line) ever stopped being skippable by a plain
    ``np.loadtxt(path, delimiter=",")`` -- the way existing notebooks call it,
    with no ``comments=`` argument. The read_run comparison is kept underneath
    as an extra regression guard, anchored to those same literals rather than
    being the only assertion.
    """
    run_dir = tmp_path / "muon_r1000"
    run_dir.mkdir()
    (run_dir / "fa.dat").write_text(
        axion_grid.HEADER
        + axion_grid.format_q_header(np.array([0.01, 4.008])) + "\n"
        + "1.00000e+08,1.5,2.5\n"
        + "2.00000e+08,3.5,4.5\n"
    )
    (run_dir / "meta.json").write_text(json.dumps({"mode": "fbe"}))

    raw = np.loadtxt(str(run_dir / "fa.dat"), delimiter=",")
    np.testing.assert_allclose(raw, [[1.0e8, 1.5, 2.5], [2.0e8, 3.5, 4.5]])

    _, f_a, f, _ = axion_grid.read_run(str(run_dir))
    np.testing.assert_allclose(np.column_stack([f_a, f]), raw)


def test_read_run_handles_number_density_runs(tmp_path):
    """nbe runs have no momentum axis: Y.dat (not fa.dat), q is None, f is (N, 1)."""
    run_dir = tmp_path / "muon_r1000"
    run_dir.mkdir()
    (run_dir / "Y.dat").write_text(
        axion_grid.HEADER_NUMBER_DENSITY
        + "1.00000e+08,3.25000e-09\n"
        + "2.00000e+08,4.50000e-09\n"
    )
    (run_dir / "meta.json").write_text(json.dumps({"lepton": "muon", "mode": "nbe"}))

    # No fa.dat exists, so read_run only succeeds here if it actually opens Y.dat.
    assert not (run_dir / "fa.dat").exists()

    meta, f_a, f, q = axion_grid.read_run(str(run_dir))

    assert meta["mode"] == "nbe"
    assert q is None
    np.testing.assert_allclose(f_a, [1.0e8, 2.0e8])
    assert f.shape == (2, 1)
    np.testing.assert_allclose(f, [[3.25e-9], [4.5e-9]])
