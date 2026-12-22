from src.report_figures import (
    FIGURE_CAPTIONS,
    render_architecture_png,
    render_confusion_matrix_png,
    write_drawio,
)


def test_architecture_png_and_drawio_source(tmp_path):
    png = tmp_path / "architecture.png"
    drawio = tmp_path / "architecture.drawio"
    render_architecture_png(png)
    write_drawio(drawio)

    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png.stat().st_size > 1000
    xml = drawio.read_text(encoding="utf-8")
    assert "<mxfile" in xml
    assert "Safety First" in xml
    assert "Emergency stop" in xml


def test_confusion_matrix_png(tmp_path):
    png = tmp_path / "confusion_matrix.png"
    render_confusion_matrix_png([[8, 1], [0, 9]], ["acne", "eczema"], png)
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png.stat().st_size > 1000


def test_figure_captions_use_sequential_ieee_numbering():
    assert FIGURE_CAPTIONS["fig1"].startswith("Fig. 1.")
    assert FIGURE_CAPTIONS["fig2"].startswith("Fig. 2.")
    assert FIGURE_CAPTIONS["fig3"].startswith("Fig. 3.")
