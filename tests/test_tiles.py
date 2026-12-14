import pytest

from fair_solar import tiles


def test_parse_tile_and_transform() -> None:
    assert tiles.parse_tile("OAM-971270-998982-21.tif") == (971270, 998982, 21)
    assert tiles.parse_tile("x/y/5-6-3.PNG") == (5, 6, 3)
    for bad in ("chip_0001.tif", "OAM-8-9-3.tif", "OAM-1-1-31.tif"):
        with pytest.raises(ValueError):
            tiles.parse_tile(bad)
    a, b, c, d, e, f = tiles.tile_transform("OAM-0-0-0.tif", 256, 256)
    assert (b, d) == (0.0, 0.0) and a > 0 and e < 0
    assert c == pytest.approx(-tiles.WEB_MERCATOR_ORIGIN_M) and f == pytest.approx(tiles.WEB_MERCATOR_ORIGIN_M)
    assert tiles.tile_gsd_m("OAM-0-0-0.tif", 256) == pytest.approx(tiles.WEB_MERCATOR_WIDTH_M / 256)


def test_spatial_split_keeps_blocks_together() -> None:
    names = [f"OAM-{x}-{y}-21.tif" for x in range(8) for y in range(8)]
    train, val = tiles.spatial_split(names, 0.25, 42, 4)
    assert sorted(train + val) == names and val and train
    assert tiles.spatial_split(names, 0.25, 42, 4) == (train, val)

    def block(name: str) -> tuple[int, int, int]:
        x, y, z = tiles.parse_tile(name)
        return x // 4, y // 4, z

    assert {block(n) for n in train}.isdisjoint({block(n) for n in val})


def test_spatial_split_needs_two_blocks() -> None:
    names = [f"OAM-{x}-{y}-21.tif" for x in (8, 9) for y in (8, 9)]  # one 4x4 block
    with pytest.raises(ValueError, match="two 4x4-tile blocks"):
        tiles.spatial_split(names, 0.2, 42, 4)
    train, val = tiles.spatial_split(names, 0.5, 42, 1)
    assert sorted(train + val) == sorted(names) and val
