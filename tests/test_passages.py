"""Every point keeps the sentence that introduces it."""

from ragdemo.chunking.passages import Passage, split_passages
from ragdemo.chunking.points import Piece


def test_points_carry_the_opening_and_the_closing_text_does_not() -> None:
    pieces = [
        Piece(None, "It is prohibited:"),
        Piece("b", "to score people;"),
        Piece("b bis", "to deceive them."),
        Piece(None, "Point (b) has exceptions."),
    ]
    assert split_passages(pieces) == [
        Passage("pnt_b", "b", "It is prohibited:", "to score people;"),
        Passage("pnt_ba", "b bis", "It is prohibited:", "to deceive them."),
        Passage("prt_1", None, "", "Point (b) has exceptions."),
    ]


def test_the_opening_is_the_text_just_before_the_points() -> None:
    pieces = [
        Piece(None, "The Office may inspect."),
        Piece(None, "During an inspection it may:"),
        Piece("a", "enter;"),
    ]
    assert split_passages(pieces) == [
        Passage("prt_1", None, "", "The Office may inspect."),
        Passage("pnt_a", "a", "During an inspection it may:", "enter;"),
    ]


def test_subparagraphs_without_points_are_numbered_parts() -> None:
    passages = split_passages([Piece(None, "One."), Piece(None, "Two.")])
    assert [passage.position for passage in passages] == ["prt_1", "prt_2"]
