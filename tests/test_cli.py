from paperlens.cli import main


def test_inspect_prints_paper_summary(sample_pdf, capsys):
    main(["inspect", "--dir", str(sample_pdf.parent), "--show", "1"])
    out = capsys.readouterr().out
    assert "toy-transformer-paper" in out
    assert "sections: 3" in out
    assert "[toy-transformer-paper::c0000] Abstract p1-1" in out


def test_inspect_empty_dir(tmp_path, capsys):
    main(["inspect", "--dir", str(tmp_path)])
    assert "No PDFs found" in capsys.readouterr().out
