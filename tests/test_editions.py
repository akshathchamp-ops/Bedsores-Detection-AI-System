"""The two editions: bedside (camera and pressure mat) and Open Wound Detection (camera only)."""

from derma.ui.server import build_mat, page, parse_args


def test_open_wound_detection_page():
    html = page("wound").decode()
    assert 'data-edition="wound"' in html and 'data-edition="bedside"' not in html
    assert "<title>Open Wound Detection</title>" in html


def test_bedside_page():
    html = page("bedside").decode()
    assert 'data-edition="bedside"' in html and "<title>Derma - Bedside</title>" in html


def test_open_wound_detection_never_opens_a_mat():
    for extra in ([], ["--mat", "sim"], ["--mat", "/dev/ttyUSB0"]):
        mat = build_mat(parse_args(["--edition", "wound", *extra]))
        assert mat.status == "off" and not mat.simulate


def test_simulated_one_sensor_mat(tmp_path):
    mat = build_mat(parse_args(["--mat", "sim-load", "--log-dir", str(tmp_path)]))
    try:
        assert mat.simulate == "load" and mat.load.memory is None     # demo values are never remembered
    finally:
        mat.running = False


def test_a_real_mat_remembers_its_load_sensor_zero(tmp_path):
    mat = build_mat(parse_args(["--mat", "off", "--log-dir", str(tmp_path)]))
    assert mat.status == "off"
    args = parse_args(["--mat", "/dev/does-not-exist", "--log-dir", str(tmp_path)])
    mat = build_mat(args)
    try:
        assert mat.load.memory == tmp_path / "load_sensor.json"
    finally:
        mat.running = False
