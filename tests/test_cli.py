from unittest.mock import patch
from commitgen.cli import select_menu

def test_select_menu_down_enter():
    # Mock read_key to simulate pressing Down, then Enter
    with patch("commitgen.cli.read_key") as mock_read:
        mock_read.side_effect = ["down", "enter"]
        options = [("a", "Option A"), ("b", "Option B"), ("c", "Option C")]
        selected = select_menu(options, "Test selection", window_size=5)
        assert selected == 1  # Highlights B (index 1)

def test_select_menu_up_enter():
    # Mock read_key to simulate pressing Up (wrapping around to the end), then Enter
    with patch("commitgen.cli.read_key") as mock_read:
        mock_read.side_effect = ["up", "enter"]
        options = [("a", "Option A"), ("b", "Option B"), ("c", "Option C")]
        selected = select_menu(options, "Test selection", window_size=5)
        assert selected == 2  # Highlights C (index 2)
