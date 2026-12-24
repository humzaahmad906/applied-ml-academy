from flatlog.cli import main

PEOPLE = ["--people", "Ann,Ben,Cara"]


def test_the_full_report(tmp_path, capsys):
    path = tmp_path / "shared.csv"
    path.write_text(
        "2026-03-01,food,9.00,lunch,Ann\n2026-03-02,home,30.00,water,Ben\n", encoding="utf-8"
    )
    assert main([str(path), *PEOPLE]) == 0
    assert capsys.readouterr().out == (
        "Ann          -4.00\n"
        "Ben          17.00\n"
        "Cara        -13.00\n"
        "Cara pays Ben 13.00\n"
        "Ann pays Ben 4.00\n"
    )


def test_a_bad_line_gives_code_1_and_no_report(tmp_path, capsys):
    path = tmp_path / "shared.csv"
    path.write_text("2026-03-01,food,9.00,lunch,Dan\n", encoding="utf-8")
    assert main([str(path), *PEOPLE]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "line 1" in captured.err
    assert "Dan" in captured.err
