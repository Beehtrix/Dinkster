"""Points preserve frame order, visibility and source-pixel meaning in transport."""

import io
import json

import pytest
from dinkster_values import POINTS_TYPE, Point, Points, TypeRegistry
from dinkster_values.registry import InvalidRenditionRequest, register_core_types
from PIL import Image


def test_points_transport_preserves_frames_and_scales_each_axis() -> None:
    registry = TypeRegistry()
    register_core_types(registry)
    source = Points(320, 80, ((Point(12, 30), Point(200, 40, False)), (), (Point(16, 20),)))
    spec = registry.spec(POINTS_TYPE)
    received = spec.decode(spec.encode(source))
    assert isinstance(received, Points)
    scaled = received.scaled(160, 240)
    assert scaled.frames == ((Point(6, 90), Point(100, 120, False)), (), (Point(8, 60),))
    preview = registry.render(registry.wrap(POINTS_TYPE, scaled), "points")
    assert json.loads(preview.data) == {
        "width": 160,
        "height": 240,
        "frames": [
            [{"x": 6, "y": 90, "visible": True}, {"x": 100, "y": 120, "visible": False}],
            [],
            [{"x": 8, "y": 60, "visible": True}],
        ],
    }
    value = registry.wrap(POINTS_TYPE, source)
    png = registry.renditions_of(POINTS_TYPE)[0]
    for frame, visible in ((0, True), (1, False), (2, False)):
        parameters = png.normalize_parameters({"batch": str(frame)}, value.meta.entries)
        picture = Image.open(io.BytesIO(registry.render(value, "png", parameters).data))
        assert picture.size == (320, 80)
        assert (picture.getpixel((12, 30)) == (255, 255, 255)) is visible
        assert picture.getpixel((200, 40)) == (32, 32, 32)
    with pytest.raises(InvalidRenditionRequest):
        png.normalize_parameters({"batch": "3"}, value.meta.entries)
