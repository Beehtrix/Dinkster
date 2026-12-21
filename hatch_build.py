"""Build folded wheels from checkouts and self-contained source archives."""

import json
import tempfile
import tomllib
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, object]) -> None:
        if self.target_name == "sdist":
            text = Path(self.root, "pyproject.toml").read_text(encoding="utf-8")
            config = tomllib.loads(text)
            wheel = config["tool"]["hatch"]["build"]["targets"]["wheel"]
            sources = wheel["force-include"]
            included = {str(Path(__file__)): "hatch_build.py"}
            for source, destination in sources.items():
                bundled = (
                    source
                    if any(Path(source).is_relative_to(package) for package in wheel["packages"])
                    else f"_sources/{destination.replace('/', '-')}"
                )
                included[source] = bundled
                text = text.replace(f"{json.dumps(source)} =", f"{json.dumps(bundled)} =")
            text = text.replace(json.dumps(self.config["path"]), '"hatch_build.py"')
            # Only the archive gets local build paths; checkout builds keep their live peers.
            self._staged_config = tempfile.TemporaryDirectory(prefix="dinkster-sdist-")
            project = Path(self._staged_config.name, "pyproject.toml")
            project.write_text(text, encoding="utf-8")
            included[str(project)] = "pyproject.toml"
            build_data["force_include"] = included
            return
        manifest = Path(self.root, "src/dinkster/frontend_bundle/manifest.json")
        if manifest.is_file():
            frontend = json.loads(manifest.read_text(encoding="utf-8"))
            if "workflowVersion" in frontend:
                if frontend["workflowVersion"] != frontend["version"]:
                    raise ValueError("The workflow compiler must match the bundled frontend")
                build_data["dependencies"].append(f"dinkster-workflow=={frontend['version']}")
        if version != "editable":
            return
        # Contributor metadata comes from the stamped capture, imports from the checkout.
        root = Path(self.config.get("live-root", self.root))
        directories = self.build_config.dev_mode_dirs
        directories.extend(str((root / path).parent) for path in self.build_config.packages)
        for source, destination in list(self.build_config.force_include.items()):
            if len(Path(destination).parts) == 1 and Path(source).name == destination:
                directories.append(
                    str(root / Path(source).relative_to(self.root, walk_up=True).parent)
                )
                del self.build_config.force_include[source]

    def finalize(self, version: str, build_data: dict[str, object], artifact_path: str) -> None:
        if self.target_name == "sdist":
            self._staged_config.cleanup()
