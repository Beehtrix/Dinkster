"""Cold portable LOAD3D_CAMERA values retain the complete public camera dictionary."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import pytest
from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_STRING,
    LOAD3D_CAMERA_TYPE,
    LOAD3D_MODEL_INFO_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    TypeRegistry,
)
from dinkster_api.v1 import register_inference_types as register_types
from dinkster_graph import Graph, GraphNode, Link

from dinkster.compose import PackSpec, ServingComposer
from tests.async_scenarios import run_scenario

PERSPECTIVE = {
    "position": {"x": 1, "y": 2.5, "z": -3},
    "target": {"x": 0.0, "y": 1, "z": 2},
    "zoom": 1.25,
    "cameraType": "perspective",
    "fov": 45,
    "quaternion": {"x": 0, "y": 0.5, "z": 0, "w": 1},
    "useCustomUp": True,
    "aspect": 16 / 9,
    "near": 0.01,
    "far": 1000,
    "extension": {"label": "source", "nested": (1, 2)},
}
ORTHOGRAPHIC = {
    "position": {"x": -4.0, "y": 3, "z": 8},
    "target": {"x": 0, "y": 0, "z": 0},
    "zoom": 2,
    "cameraType": "orthographic",
    "frustum": {"left": -2, "right": 2.0, "top": 3, "bottom": -3.0},
}
MODEL_INFO = [
    {
        "position": {"x": -3, "y": 2.5, "z": 8},
        "quaternion": {"x": 0, "y": 0.5, "z": 0, "w": 1},
        "scale": {"x": 2, "y": 0, "z": -1.5},
        "extension": {"label": "first"},
    },
    {
        "position": {"x": 7, "y": -4, "z": 1},
        "quaternion": {"x": 0.5, "y": 0, "z": 0, "w": 0.5},
        "scale": {"x": 1, "y": 3, "z": 4},
    },
]


@pytest.mark.parametrize(
    ("type_id", "value", "expected"),
    (
        (
            LOAD3D_CAMERA_TYPE,
            PERSPECTIVE,
            {**PERSPECTIVE, "extension": {"label": "source", "nested": [1, 2]}},
        ),
        (LOAD3D_CAMERA_TYPE, ORTHOGRAPHIC, ORTHOGRAPHIC),
        (LOAD3D_CAMERA_TYPE, [ORTHOGRAPHIC, ORTHOGRAPHIC], [ORTHOGRAPHIC, ORTHOGRAPHIC]),
        (LOAD3D_CAMERA_TYPE, [], []),
        (LOAD3D_MODEL_INFO_TYPE, MODEL_INFO, MODEL_INFO),
        (LOAD3D_MODEL_INFO_TYPE, [], []),
        (LOAD3D_CAMERA_TYPE, None, None),
        (LOAD3D_MODEL_INFO_TYPE, None, None),
    ),
)
def test_camera_metadata_json_renditions(type_id: str, value: object, expected: object) -> None:
    registry = TypeRegistry()
    register_types(registry)
    register_types(registry)
    wrapped = registry.wrap(type_id, value)
    rendered = registry.render(wrapped, "json")
    assert rendered.kind == "json"
    assert rendered.mime == "application/json"
    assert json.loads(rendered.data) == expected
    assert registry.render(wrapped).data == rendered.data


def test_camera_lists_round_trip_in_order_and_reject_invalid_members() -> None:
    registry = TypeRegistry()
    register_types(registry)
    spec = registry.spec(LOAD3D_CAMERA_TYPE)
    cameras = [PERSPECTIVE, {**ORTHOGRAPHIC, "up": {"x": 0.0, "y": 0.0, "z": -1.0}}]
    encoded = spec.encode(cameras)
    assert spec.decode(encoded) == cameras
    assert spec.fingerprint is not None
    assert spec.fingerprint(cameras) != spec.fingerprint(cameras[::-1])
    for invalid in ([PERSPECTIVE, None], [PERSPECTIVE, {}], [[PERSPECTIVE]]):
        with pytest.raises(ValueError):
            spec.encode(invalid)


class CameraSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="load3d-camera-fixture.source",
            body=(
                Input("empty", TypeExpr.concrete(CORE_BOOLEAN), default=False),
                Output("camera", TypeExpr.concrete(LOAD3D_CAMERA_TYPE)),
                Output("model_info", TypeExpr.concrete(LOAD3D_MODEL_INFO_TYPE)),
            ),
        )

    @classmethod
    def execute(cls, *, empty: bool = False) -> Mapping[str, object]:
        return cls.outputs(
            camera=None if empty else PERSPECTIVE,
            model_info=None if empty else MODEL_INFO,
        )


class CameraConsumer(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="load3d-camera-fixture.consumer",
            body=(
                Input("camera", TypeExpr.concrete(LOAD3D_CAMERA_TYPE)),
                Input("model_info", TypeExpr.concrete(LOAD3D_MODEL_INFO_TYPE)),
                Output("result", TypeExpr.concrete(CORE_STRING)),
            ),
        )

    @classmethod
    def execute(cls, *, camera: object, model_info: object) -> Mapping[str, object]:
        assert camera == PERSPECTIVE
        assert model_info == MODEL_INFO
        return cls.outputs(result="camera")


class CameraTransportConsumer(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="load3d-camera-transport.consumer",
            body=(
                Input("camera", TypeExpr.concrete(LOAD3D_CAMERA_TYPE)),
                Input("model_info", TypeExpr.concrete(LOAD3D_MODEL_INFO_TYPE)),
                Output("camera", TypeExpr.concrete(LOAD3D_CAMERA_TYPE)),
                Output("model_info", TypeExpr.concrete(LOAD3D_MODEL_INFO_TYPE)),
            ),
        )

    @classmethod
    def execute(cls, *, camera: object, model_info: object) -> Mapping[str, object]:
        assert (camera, model_info) in ((None, None), (PERSPECTIVE, MODEL_INFO))
        return cls.outputs(camera=camera, model_info=model_info)


@pytest.mark.parametrize("in_process", (True, False))
def test_load3d_camera_co_located_host_modes_run_twice(tmp_path: Path, in_process: bool) -> None:
    async def scenario() -> None:
        (tmp_path / "load3d_camera_fixture.py").write_text(
            "from test_load3d_camera_codec import CameraConsumer, CameraSource\n"
            "from dinkster_api.v1 import register_inference_types as register_types\n"
            "NODES = (CameraSource, CameraConsumer)\n",
            encoding="ascii",
        )
        fixture = tmp_path / "dinkster-pack.toml"
        fixture.write_text(
            '[pack]\nname="load3d-camera-fixture"\npublisher="dinkster"\n'
            'namespaces=["load3d-camera-fixture"]\n[pack.entry]\n'
            'nodes="load3d_camera_fixture:NODES"\ntypes="load3d_camera_fixture:register_types"\n',
            encoding="ascii",
        )
        composer = ServingComposer(
            worker_env={
                "CUDA_VISIBLE_DEVICES": "",
                "DINKSTER_ACCELERATOR": "cpu",
                "PYTHONPATH": os.pathsep.join((str(tmp_path), str(Path(__file__).parent))),
            }
        )
        try:
            for manifest in (fixture,):
                await composer.add_pack(
                    PackSpec(
                        manifest=manifest,
                        in_process=in_process,
                        worker_group=None if in_process else "load3d-camera-fixture",
                        group_manifests=() if in_process else (fixture,),
                    )
                )
            graph = Graph(
                nodes={
                    "source": GraphNode("load3d-camera-fixture.source"),
                    "consumer": GraphNode(
                        "load3d-camera-fixture.consumer",
                        {
                            "camera": Link("source", "camera"),
                            "model_info": Link("source", "model_info"),
                        },
                    ),
                }
            )
            engine = composer.composition.make_engine(lambda _event: None)
            for _ in range(2):
                result = await engine.run(graph, ["consumer"])
                assert result.outputs["consumer"]["result"].resolve() == "camera"
        finally:
            await composer.close()

    run_scenario(scenario())


@pytest.mark.parametrize("empty", (False, True))
def test_load3d_camera_crosses_distinct_isolated_workers_with_cached_replay(
    tmp_path: Path, empty: bool
) -> None:
    async def scenario() -> None:
        test_directory = Path(__file__).parent
        modules = {
            "load3d_camera_source": ("CameraSource", "load3d-camera-fixture"),
            "load3d_camera_consumer": ("CameraTransportConsumer", "load3d-camera-transport"),
        }
        manifests: dict[str, Path] = {}
        for module, (node, namespace) in modules.items():
            (tmp_path / f"{module}.py").write_text(
                f"from test_load3d_camera_codec import {node}\n"
                "from dinkster_api.v1 import register_inference_types as register_types\n"
                f"NODES = ({node},)\n",
                encoding="ascii",
            )
            manifest = tmp_path / f"{module}-pack.toml"
            manifest.write_text(
                f'[pack]\nname="{module}"\npublisher="dinkster"\n'
                f'namespaces=["{namespace}"]\n[pack.entry]\n'
                f'nodes="{module}:NODES"\ntypes="{module}:register_types"\n',
                encoding="ascii",
            )
            manifests[module] = manifest
        composer = ServingComposer(
            cache_mode="layered",
            cache_dir=tmp_path / "cache",
            worker_env={
                "CUDA_VISIBLE_DEVICES": "",
                "DINKSTER_ACCELERATOR": "cpu",
                "PYTHONPATH": os.pathsep.join((str(tmp_path), str(test_directory))),
            },
        )
        try:
            await composer.add_pack(
                PackSpec(
                    manifest=manifests["load3d_camera_source"],
                    worker_group="load3d-camera-source",
                    group_manifests=(manifests["load3d_camera_source"],),
                )
            )
            await composer.add_pack(
                PackSpec(
                    manifest=manifests["load3d_camera_consumer"],
                    worker_group="load3d-camera-consumer",
                    group_manifests=(manifests["load3d_camera_consumer"],),
                )
            )
            graph = Graph(
                nodes={
                    "source": GraphNode("load3d-camera-fixture.source", {"empty": empty}),
                    "consumer": GraphNode(
                        "load3d-camera-transport.consumer",
                        {
                            "camera": Link("source", "camera"),
                            "model_info": Link("source", "model_info"),
                        },
                    ),
                }
            )
            engine = composer.composition.make_engine(lambda _event: None)
            first = await engine.run(graph, ["consumer"])
            assert first.outputs["consumer"]["camera"].type_id == LOAD3D_CAMERA_TYPE
            assert first.outputs["consumer"]["model_info"].type_id == LOAD3D_MODEL_INFO_TYPE
            assert first.outputs["consumer"]["camera"].resolve() == (None if empty else PERSPECTIVE)
            assert first.outputs["consumer"]["model_info"].resolve() == (
                None if empty else MODEL_INFO
            )
            assert set(first.executed) == {"source", "consumer"}
            replay = await engine.run(graph, ["consumer"])
            assert replay.outputs["consumer"]["camera"].resolve() == (
                None if empty else PERSPECTIVE
            )
            assert replay.outputs["consumer"]["model_info"].resolve() == (
                None if empty else MODEL_INFO
            )
            assert set(replay.cached) == {"source", "consumer"}
        finally:
            await composer.close()

    run_scenario(scenario())
