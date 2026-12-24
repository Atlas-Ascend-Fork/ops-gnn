# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Architecture-independent build and wheel packaging regressions."""

import contextlib
from email.parser import Parser
import importlib.util
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KERNEL_LABELS = {"A2": "A2-A3", "A3": "A2-A3", "A2-A3": "A2-A3", "950": "950"}
BUILD_ENVIRONMENT = (
    "BUILD_DOCS", "NPU_ARCH", "TARGET_NPU_ARCH", "CANN_TARGET", "NPU_SMI_BIN",
    "OPSGNN_PREBUILT_DIR", "OPSGNN_PREBUILT_ROOT", "OPSGNN_SOURCE_ROOT",
    "OPSGNN_CMAKE_BUILD_TYPE", "OPSGNN_BUILD_VERSION", "OPSGNN_BUILD_TAG",
    "OPSGNN_BUILD_EXPERIMENTAL", "CMAKE_BUILD_PARALLEL_LEVEL",
)


@unittest.skipUnless(importlib.util.find_spec("setuptools"), "packaging tests require setuptools")
class TestPackaging(unittest.TestCase):
    @staticmethod
    def write_prebuilt_tree(directory, target, architecture, experimental="ON"):
        source = directory / "native_source"
        kernel_directory = source / "output" / "kernel"
        kernel_directory.mkdir(parents=True)
        build = directory / "prebuilt"
        build.mkdir()
        cache = (
            f"NPU_ARCH:STRING={architecture}\n"
            f"CANN_TARGET:STRING={target}\n"
            f"OPSGNN_BUILD_EXPERIMENTAL:BOOL={experimental}\n"
            f"CMAKE_HOME_DIRECTORY:INTERNAL={source}\n"
        )
        (build / "CMakeCache.txt").write_text(cache, encoding="utf-8")
        (build / "lib_pybind.so").write_bytes(b"selected pybind")
        filename = f"libopsgnn_npu_kernel-{KERNEL_LABELS[target.upper()]}.so"
        (kernel_directory / filename).write_bytes(b"selected kernel")
        return build

    @staticmethod
    def write_wheel_fixture(directory):
        package = directory / "python" / "ops_gnn"
        for label in ("A2-A3", "950"):
            native = package / label
            native.mkdir()
            (native / "_pybind.so").write_bytes(f"pybind:{label}".encode())
            filename = f"libopsgnn_npu_kernel-{KERNEL_LABELS[label]}.so"
            (native / filename).write_bytes(f"kernel:{KERNEL_LABELS[label]}".encode())
        for label in ("A2", "A3"):
            legacy = package / label
            legacy.mkdir()
            (legacy / "_pybind.so").write_bytes(b"obsolete device binding")
            (legacy / f"libopsgnn_npu_kernel-{label}.so").write_bytes(b"obsolete device kernel")
        (package / "_pybind.so").write_bytes(b"obsolete unlabelled pybind")
        (package / "libopsgnn_npu_kernel.so").write_bytes(b"obsolete unlabelled kernel")

    @staticmethod
    def experimental_import_error(module_name):
        import builtins

        real_import = builtins.__import__

        def importing(name, *args, **kwargs):
            if name == "ops_gnn.experimental":
                raise ModuleNotFoundError(f"No module named '{module_name}'", name=module_name)
            return real_import(name, *args, **kwargs)

        return importing

    def setUp(self):
        self.contexts = contextlib.ExitStack()
        self.addCleanup(self.contexts.close)
        self.temporary = Path(self.contexts.enter_context(tempfile.TemporaryDirectory(prefix="opsgnn-packaging-")))
        self.contexts.callback(os.chdir, Path.cwd())
        self.contexts.enter_context(patch.dict(os.environ, dict(os.environ), clear=True))
        self.output = io.StringIO()
        self.contexts.enter_context(contextlib.redirect_stdout(self.output))
        self.contexts.enter_context(contextlib.redirect_stderr(self.output))
        self.case_number = 0

    def load_setup(self, environment=None, experimental_ops=None):
        """Load the real setup script into an isolated package without compiling."""
        import setuptools

        self.case_number += 1
        directory = self.temporary / str(self.case_number)
        package = directory / "python" / "ops_gnn"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text('"""Packaging fixture."""\n', encoding="utf-8")
        (directory / "setup.py").write_text("# Packaging fixture\n", encoding="utf-8")
        shutil.copytree(PROJECT_ROOT / "experimental", directory / "experimental")
        unbuilt = directory / "experimental" / "unbuilt_operator"
        unbuilt.mkdir()
        (unbuilt / "__init__.py").write_text("sentinel = True\n")
        if experimental_ops is not None:
            output = directory / "output"
            output.mkdir()
            for target, ops in experimental_ops.items():
                architecture = "dav-3510" if target == "950" else "dav-2201"
                (output / f"experimental_manifest_{target}.txt").write_text(
                    f"OPSGNN_BUILD_EXPERIMENTAL=ON\nNPU_ARCH={architecture}\nCANN_TARGET={target}\n"
                    + "".join(f"OP={name}\n" for name in ops))
            common = directory / "experimental" / "common" / "nested"
            common.mkdir(parents=True)
            (common / "__init__.py").write_text("value = 1\n")
            (common.parent / "__init__.py").write_text("from .nested import value\n")
        for name in ("MANIFEST.in", "README.md", "LICENSE"):
            shutil.copy2(PROJECT_ROOT / name, directory / name)
        os.chdir(directory)
        for variable in BUILD_ENVIRONMENT:
            os.environ.pop(variable, None)
        os.environ["BUILD_DOCS"] = "1" if experimental_ops is None else "0"
        os.environ.update(environment or {})
        metadata = {}

        def capture_setup(**attributes):
            metadata.update(attributes)

        with patch.object(setuptools, "setup", capture_setup):
            spec = importlib.util.spec_from_file_location("packaging_setup", PROJECT_ROOT / "setup.py")
            module = importlib.util.module_from_spec(spec)
            if experimental_ops is None:
                spec.loader.exec_module(module)
            else:
                with patch("subprocess.run"):
                    spec.loader.exec_module(module)
        return module, metadata, directory

    def build_wheel(self, module, metadata, directory):
        distribution = module.BinaryDistribution({
            name: value for name, value in metadata.items() if name != "distclass"
        })
        distribution.script_name = "setup.py"
        build = distribution.get_command_obj("build")
        build.ensure_finalized()
        for label in ("A2", "A3", "A2-A3", "950"):
            stale = Path(build.build_lib) / "ops_gnn" / label / "stale.so"
            stale.parent.mkdir(parents=True, exist_ok=True)
            stale.write_bytes(b"previous build")
        wheel = distribution.get_command_obj("bdist_wheel")
        wheel.dist_dir = str(directory / "wheelhouse")
        wheel.ensure_finalized()
        wheel.run()
        artifacts = list((directory / "wheelhouse").glob("*.whl"))
        self.assertEqual(len(artifacts), 1)
        return artifacts[0]

    def assert_wheel_contents(self, wheel_path, version, labels, build_tag=""):
        if build_tag:
            self.assertTrue(wheel_path.name.startswith(f"ops_gnn-{version}-{build_tag}-"))
        else:
            self.assertRegex(wheel_path.name, rf"^ops_gnn-{re.escape(version)}-[^0-9]")
        with ZipFile(wheel_path) as archive:
            native_files = {name for name in archive.namelist() if name.endswith(".so")}
            expected = {
                f"ops_gnn/{label}/{filename}"
                for label in labels
                for filename in ("_pybind.so", f"libopsgnn_npu_kernel-{KERNEL_LABELS[label]}.so")
            }
            self.assertEqual(native_files, expected)
            for label in labels:
                self.assertEqual(archive.read(f"ops_gnn/{label}/_pybind.so"), f"pybind:{label}".encode())
                filename = f"ops_gnn/{label}/libopsgnn_npu_kernel-{KERNEL_LABELS[label]}.so"
                self.assertEqual(archive.read(filename), f"kernel:{KERNEL_LABELS[label]}".encode())
            metadata_path = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
            wheel_metadata = Parser().parsestr(archive.read(metadata_path).decode())
            self.assertEqual(wheel_metadata["Version"], version)
            wheel_info_path = next(name for name in archive.namelist() if name.endswith(".dist-info/WHEEL"))
            wheel_info = Parser().parsestr(archive.read(wheel_info_path).decode())
            self.assertEqual(wheel_info["Build"], build_tag or None)

    def test_resolve_build_targets(self):
        cases = [
            ({}, ("a2", "950")),
            ({"CANN_TARGET": "a2"}, ("a2",)),
            ({"CANN_TARGET": "A3"}, ("a3",)),
            ({"CANN_TARGET": "950"}, ("950",)),
            ({"NPU_ARCH": "dav-2201"}, ("a2",)),
            ({"NPU_ARCH": "dav-3510"}, ("950",)),
            ({"TARGET_NPU_ARCH": "dav-2201"}, ("a2",)),
            ({"TARGET_NPU_ARCH": "dav-3510"}, ("950",)),
            ({"NPU_ARCH": "dav-2201", "CANN_TARGET": "a3"}, ("a3",)),
            ({"NPU_ARCH": "dav-3510", "CANN_TARGET": "950"}, ("950",)),
            ({"NPU_ARCH": "dav-2201", "TARGET_NPU_ARCH": "dav-3510"}, ("a2",)),
        ]
        for environment, expected in cases:
            with self.subTest(environment=environment):
                module, metadata, _ = self.load_setup(environment)
                self.assertEqual(module.BUILD_TARGETS, expected)
                self.assertEqual(metadata["version"], module.PACKAGE_VERSION)
                self.assertNotIn("+", metadata["version"])

    def test_invalid_or_conflicting_targets_fail(self):
        cases = [
            {"CANN_TARGET": "unsupported"},
            {"NPU_ARCH": "arch22"},
            {"TARGET_NPU_ARCH": "unsupported"},
            {"NPU_ARCH": "dav-2201", "CANN_TARGET": "950"},
            {"NPU_ARCH": "dav-3510", "CANN_TARGET": "a2"},
            {"NPU_ARCH": "dav-3510", "CANN_TARGET": "a3"},
        ]
        for environment in cases:
            with self.subTest(environment=environment), self.assertRaises(ValueError):
                self.load_setup(environment)

    def test_native_build_only_schedules_requested_targets(self):
        cases = [
            ({}, ["a2", "950"]), ({"CANN_TARGET": "a2"}, ["a2"]),
            ({"CANN_TARGET": "a3"}, ["a3"]), ({"CANN_TARGET": "950"}, ["950"]),
        ]
        for environment, expected in cases:
            with self.subTest(environment=environment):
                module, _, _ = self.load_setup(environment)
                build = Mock()
                with patch.object(module, "build_with_cmake", build):
                    module.prepare_native_libraries()
                self.assertEqual([call.args[0] for call in build.call_args_list], expected)

    def test_cmake_commands_use_matching_architecture(self):
        for target, architecture in (("a2", "dav-2201"), ("a3", "dav-2201"), ("950", "dav-3510")):
            with self.subTest(target=target):
                module, _, directory = self.load_setup({"CANN_TARGET": target})
                os.environ["ASCEND_HOME_PATH"] = str(directory / "cann")
                with patch.object(module.subprocess, "run") as run:
                    module.build_with_cmake(target)
                configure = run.call_args_list[0]
                self.assertIn(f"-DCANN_TARGET={target}", configure.args[0])
                self.assertIn(f"-DNPU_ARCH={architecture}", configure.args[0])
                self.assertEqual(configure.args[0][-1], f"build/cmake_python_{target}")
                self.assertTrue(configure.kwargs["check"])
                self.assertEqual(
                    run.call_args_list[1].args[0],
                    ["cmake", "--build", f"build/cmake_python_{target}", "--parallel", "4"],
                )

    def test_cmake_uses_requested_python_build_type(self):
        for build_type in (None, "Debug", "Release"):
            with self.subTest(build_type=build_type):
                environment = {"CANN_TARGET": "950"}
                if build_type is not None:
                    environment["OPSGNN_CMAKE_BUILD_TYPE"] = build_type
                module, _, directory = self.load_setup(environment)
                os.environ["ASCEND_HOME_PATH"] = str(directory / "cann")
                with patch.object(module.subprocess, "run") as run:
                    module.build_with_cmake("950")
                configure_args = run.call_args_list[0].args[0]
                build_type_args = [arg for arg in configure_args if arg.startswith("-DCMAKE_BUILD_TYPE=")]
                self.assertEqual(build_type_args, [f"-DCMAKE_BUILD_TYPE={build_type or 'Release'}"])

    def test_prebuilt_reuse_keeps_device_names(self):
        for target, architecture in (("a2", "dav-2201"), ("a3", "dav-2201"), ("950", "dav-3510")):
            with self.subTest(target=target):
                module, _, directory = self.load_setup({"CANN_TARGET": target})
                build = self.write_prebuilt_tree(directory, target, architecture)
                module.reuse_cmake_libraries(str(build))
                destination = directory / "python" / "ops_gnn" / KERNEL_LABELS[target.upper()]
                filename = f"libopsgnn_npu_kernel-{KERNEL_LABELS[target.upper()]}.so"
                self.assertEqual((destination / "_pybind.so").read_bytes(), b"selected pybind")
                self.assertEqual((destination / filename).read_bytes(), b"selected kernel")
                self.assertEqual({path.name for path in destination.iterdir()}, {"_pybind.so", filename})

    def test_prebuilt_reuse_checks_experimental_setting_by_value(self):
        cases = (
            ("ON", "True"), ("YES", "1"), ("off", "NO"), ("0", "False"),
            ("ON", "y"), ("OFF", "N"), ("ON", "-2"), ("ON", "0.25"), ("2", "Y"),
            ("ON", "0.0"), ("ON", "0x10"), ("OFF", "IGNORE"), ("OFF", "LIB-NOTFOUND"), ("OFF", ""),
        )
        for requested, cached in cases:
            with self.subTest(requested=requested, cached=cached):
                module, _, directory = self.load_setup({"CANN_TARGET": "a2", "OPSGNN_BUILD_EXPERIMENTAL": requested})
                build = self.write_prebuilt_tree(directory, "a2", "dav-2201", experimental=cached)
                module.reuse_cmake_libraries(str(build))
                self.assertEqual((directory / "python/ops_gnn/A2-A3/_pybind.so").read_bytes(), b"selected pybind")

    def test_prebuilt_reuse_rejects_incompatible_experimental_setting(self):
        for requested, cached in (("ON", "N"), ("OFF", "Y"), ("OFF", "2"), ("ON", "invalid")):
            with self.subTest(requested=requested, cached=cached):
                module, _, directory = self.load_setup({"CANN_TARGET": "a2", "OPSGNN_BUILD_EXPERIMENTAL": requested})
                build = self.write_prebuilt_tree(directory, "a2", "dav-2201", experimental=cached)
                with self.assertRaisesRegex(ValueError, "OPSGNN_BUILD_EXPERIMENTAL"):
                    module.reuse_cmake_libraries(str(build))

    def test_prebuilt_reuse_rejects_missing_experimental_cache_key(self):
        module, _, directory = self.load_setup({"CANN_TARGET": "a2", "OPSGNN_BUILD_EXPERIMENTAL": "OFF"})
        build = self.write_prebuilt_tree(directory, "a2", "dav-2201")
        cache = build / "CMakeCache.txt"
        cache.write_text(cache.read_text().replace("OPSGNN_BUILD_EXPERIMENTAL:BOOL=ON\n", ""))
        with self.assertRaisesRegex(ValueError, "OPSGNN_BUILD_EXPERIMENTAL"):
            module.reuse_cmake_libraries(str(build))

    def test_prebuilt_reuse_rejects_wrong_device_or_architecture(self):
        for cached_target, cached_architecture in (("a3", "dav-2201"), ("a2", "dav-3510")):
            with self.subTest(target=cached_target, architecture=cached_architecture):
                module, _, directory = self.load_setup({"CANN_TARGET": "a2"})
                build = self.write_prebuilt_tree(directory, cached_target, cached_architecture)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    module.reuse_cmake_libraries(str(build))

    def test_all_prebuilt_variants_are_staged_without_rebuilding(self):
        module, _, directory = self.load_setup()
        prebuilt = directory / "prebuilt"
        source = directory / "native_source"
        kernel_directory = source / "output" / "kernel"
        kernel_directory.mkdir(parents=True)
        for target in ("a2", "a3", "950"):
            variant = prebuilt / f"variant_{target}"
            variant.mkdir(parents=True)
            (variant / "lib_pybind.so").write_bytes(KERNEL_LABELS[target.upper()].encode())
            filename = f"libopsgnn_npu_kernel-{KERNEL_LABELS[target.upper()]}.so"
            (kernel_directory / filename).write_bytes(KERNEL_LABELS[target.upper()].encode())
        os.environ["OPSGNN_PREBUILT_ROOT"] = str(prebuilt)
        os.environ["OPSGNN_SOURCE_ROOT"] = str(source)
        build = Mock(side_effect=AssertionError("prebuilt variants must not be rebuilt"))
        with patch.object(module, "build_with_cmake", build):
            module.prepare_native_libraries()
        for label in ("A2-A3", "950"):
            destination = directory / "python" / "ops_gnn" / label
            self.assertEqual((destination / "_pybind.so").read_bytes(), label.encode())
            filename = f"libopsgnn_npu_kernel-{KERNEL_LABELS[label]}.so"
            self.assertEqual((destination / filename).read_bytes(), KERNEL_LABELS[label].encode())
        build.assert_not_called()

    def test_wheel_name_and_contents_match_selected_devices(self):
        cases = [
            ({}, ("A2-A3", "950")),
            ({"CANN_TARGET": "a2"}, ("A2-A3",)),
            ({"CANN_TARGET": "a3"}, ("A2-A3",)),
            ({"CANN_TARGET": "950"}, ("950",)),
            ({"NPU_ARCH": "dav-2201"}, ("A2-A3",)),
        ]
        for environment, labels in cases:
            with self.subTest(environment=environment):
                module, metadata, directory = self.load_setup(environment)
                self.write_wheel_fixture(directory)
                artifact = self.build_wheel(module, metadata, directory)
                self.assert_wheel_contents(artifact, module.PACKAGE_VERSION, labels)

    def test_nightly_wheel_version_matches_metadata(self):
        version = "0.1.0.dev20261201"
        module, metadata, directory = self.load_setup({"OPSGNN_BUILD_VERSION": version})
        self.write_wheel_fixture(directory)
        artifact = self.build_wheel(module, metadata, directory)
        self.assert_wheel_contents(artifact, version, ("A2-A3", "950"), build_tag="")
        self.assertEqual(module.PACKAGE_VERSION, version)
        self.assertEqual(module.BUILD_TAG, "")

        module, metadata, directory = self.load_setup({
            "OPSGNN_BUILD_VERSION": version,
            "OPSGNN_BUILD_TAG": "1",
        })
        self.write_wheel_fixture(directory)
        explicit = self.build_wheel(module, metadata, directory)
        self.assert_wheel_contents(explicit, version, ("A2-A3", "950"), build_tag="1")
        self.assertEqual(module.BUILD_TAG, "1")

        _, metadata, _ = self.load_setup()
        self.assertRegex(metadata["version"], r"^0\.1\.0\.dev[0-9]{8}$")

    def test_invalid_build_tag_fails(self):
        for tag in ("abc", "1-2", "+1", "1.2"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                self.load_setup({"OPSGNN_BUILD_TAG": tag})

    def test_experimental_manifests_only_use_selected_targets(self):
        module, _, directory = self.load_setup({"CANN_TARGET": "950"})
        output = directory / "output"
        output.mkdir()
        (output / "experimental_manifest_a2.txt").write_text(
            "OPSGNN_BUILD_EXPERIMENTAL=ON\nNPU_ARCH=dav-2201\nCANN_TARGET=a2\nOP=obsolete\n")
        current = output / "experimental_manifest_950.txt"
        current.write_text("OPSGNN_BUILD_EXPERIMENTAL=ON\nNPU_ARCH=dav-3510\nCANN_TARGET=950\n")
        self.assertEqual(module.experimental_op_names(), set())
        with current.open("a") as handle:
            handle.write("OP=current\nOP=common\n")
        self.assertEqual(module.experimental_op_names(), {"current"})
        module.BUILD_TARGETS = ("a2", "950")
        self.assertEqual(module.experimental_op_names(), {"obsolete", "current"})
        current.unlink()
        with self.assertRaises(FileNotFoundError):
            module.experimental_op_names()

    def test_experimental_manifest_rejects_wrong_configuration(self):
        module, _, directory = self.load_setup({"CANN_TARGET": "950"})
        output = directory / "output"
        output.mkdir()
        manifest = output / "experimental_manifest_950.txt"
        for config in (
            "OPSGNN_BUILD_EXPERIMENTAL=OFF\nNPU_ARCH=dav-3510\nCANN_TARGET=950\n",
            "OPSGNN_BUILD_EXPERIMENTAL=ON\nNPU_ARCH=dav-2201\nCANN_TARGET=a2\n",
        ):
            with self.subTest(config=config):
                manifest.write_text(config)
                with self.assertRaises(ValueError):
                    module.experimental_op_names()

    def test_experimental_off_wheel_removes_previous_package(self):
        module, metadata, directory = self.load_setup({"OPSGNN_BUILD_EXPERIMENTAL": "OFF"})
        self.write_wheel_fixture(directory)
        distribution = module.BinaryDistribution(metadata)
        build = distribution.get_command_obj("build")
        build.ensure_finalized()
        stale = Path(build.build_lib) / "ops_gnn" / "experimental" / "old.py"
        stale.parent.mkdir(parents=True)
        stale.write_text("stale = True\n")
        artifact = self.build_wheel(module, metadata, directory)
        with ZipFile(artifact) as archive:
            self.assertFalse(any(name.startswith("ops_gnn/experimental/")
                                 for name in archive.namelist()))

    def test_empty_target_wheel_keeps_common_and_excludes_unbuilt_operator(self):
        module, metadata, directory = self.load_setup(
            {"CANN_TARGET": "950"}, experimental_ops={"950": [], "a2": ["obsolete"]})
        self.write_wheel_fixture(directory)
        artifact = self.build_wheel(module, metadata, directory)
        with ZipFile(artifact) as archive:
            names = archive.namelist()
            self.assertIn("ops_gnn/experimental/common/nested/__init__.py", names)
            self.assertFalse(any("unbuilt_operator" in name for name in names))
            package = directory / "installed"
            archive.extractall(package)
        # Import the actual package entry without loading a native extension.
        spec = importlib.util.spec_from_file_location(
            "fixture_experimental", package / "ops_gnn" / "experimental" / "__init__.py")
        imported = importlib.util.module_from_spec(spec)
        import sys
        with patch.dict(sys.modules, {spec.name: imported}):
            spec.loader.exec_module(imported)
        self.assertEqual(imported.__all__, [])

    def test_experimental_collection_ignores_absent_package(self):
        import runpy

        importing = self.experimental_import_error("ops_gnn.experimental")
        with patch("builtins.__import__", side_effect=importing):
            namespace = runpy.run_path(str(PROJECT_ROOT / "test" / "conftest.py"))
        self.assertFalse(namespace["_EXPERIMENTAL_INSTALLED"])
        self.assertTrue(namespace["pytest_ignore_collect"](
            PROJECT_ROOT / "test" / "experimental", None))

    def test_experimental_collection_does_not_hide_missing_dependencies(self):
        import runpy

        missing = "ops_gnn.experimental.broken_dependency"
        importing = self.experimental_import_error(missing)
        with patch("builtins.__import__", side_effect=importing):
            with self.assertRaises(ModuleNotFoundError) as caught:
                runpy.run_path(str(PROJECT_ROOT / "test" / "conftest.py"))
        self.assertEqual(caught.exception.name, missing)

    def test_pytest_collects_experimental_only_when_installed(self):
        import sys

        fixture = self.temporary / "collection"
        tests = fixture / "test"
        tests.mkdir(parents=True)
        shutil.copy2(PROJECT_ROOT / "test" / "conftest.py", tests / "conftest.py")
        probes = (
            ("regular/arch22", "test_regular_probe"),
            ("experimental/probe/arch22", "test_experimental_probe"),
            ("experimental/probe/arch35", "test_foreign_probe"),
        )
        for relative, name in probes:
            directory = tests / relative
            directory.mkdir(parents=True)
            for parent in (directory, *directory.parents):
                if parent == fixture:
                    break
                (parent / "__init__.py").touch()
            (directory / f"{name}.py").write_text(f"def {name}():\n    pass\n")
        package = fixture / "ops_gnn"
        package.mkdir()
        (package / "__init__.py").write_text(
            "from types import SimpleNamespace\n"
            "_pybind = SimpleNamespace(npu_arch='dav-2201')\n")
        experimental = package / "experimental"
        environment = dict(os.environ, PYTHONPATH=str(fixture), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        collector = (
            "import sys; "
            # Keep an installed editable finder from filling in the absent fixture package.
            "sys.meta_path[:] = [f for f in sys.meta_path "
            "if not getattr(f, '__module__', '').startswith('__editable__')]; "
            "import pytest; sys.exit(pytest.main(sys.argv[1:]))"
        )
        for installed in (True, False):
            if installed:
                experimental.mkdir()
                (experimental / "__init__.py").write_text("__all__ = []\n")
            else:
                (experimental / "__init__.py").unlink()
                # Remove any import bytecode before removing the fixture package.
                shutil.rmtree(experimental)
            with self.subTest(installed=installed):
                result = subprocess.run(
                    [sys.executable, "-c", collector, "--collect-only", "-q", str(tests)],
                    cwd=fixture, env=environment, capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("test_regular_probe", result.stdout)
                self.assertEqual("test_experimental_probe" in result.stdout, installed)
                self.assertNotIn("test_foreign_probe", result.stdout)


def _matching_paren(text, open_paren):
    """Return the index matching ``open_paren`` in ``text``, or -1."""
    depth = 0
    for i in range(open_paren, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _custom_command_blocks(text):
    """Yield the body of every add_custom_command(...) block in ``text``."""
    blocks = []
    start = 0
    while start < len(text):
        head = text.find("add_custom_command", start)
        if head < 0:
            break
        open_paren = text.find("(", head)
        if open_paren < 0:
            break
        close_paren = _matching_paren(text, open_paren)
        if close_paren < 0:
            break
        blocks.append(text[open_paren + 1:close_paren])
        start = close_paren + 1
    return blocks


@unittest.skipUnless(shutil.which("cmake"), "CMake installation tests require cmake")
class TestMultiTargetInstall(unittest.TestCase):
    def test_install_reports_single_target_requirement(self):
        cmake = str(Path(shutil.which("cmake")).resolve())
        environment = os.environ.copy()
        for name in ("CANN_TARGET", "NPU_ARCH", "TARGET_NPU_ARCH"):
            environment.pop(name, None)
        with tempfile.TemporaryDirectory(prefix="opsgnn-install-") as temporary:
            directory = Path(temporary)
            for architecture in ("", "dav-2201"):
                with self.subTest(architecture=architecture):
                    build = directory / (architecture or "all")
                    prefix = directory / (build.name + "-install")
                    subprocess.run([
                        cmake, "-S", str(PROJECT_ROOT), "-B", str(build),
                        "-DOPSGNN_BUILD_WHEEL=OFF", "-DWITH_PYTHON=OFF",
                        f"-DNPU_ARCH={architecture}",
                    ], env=environment, check=True, capture_output=True, text=True)
                    result = subprocess.run([
                        cmake, "--install", str(build), "--prefix", str(prefix),
                    ], env=environment, capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("single-target build", result.stdout + result.stderr)
                    self.assertIn("-DCANN_TARGET", result.stdout + result.stderr)
                    self.assertFalse(prefix.exists())


class TestCmakeCommandEscaping(unittest.TestCase):
    def test_args_commands_are_verbatim(self):
        """Custom commands passing ARGS must be VERBATIM.

        Without ``VERBATIM`` the Makefile generator writes the raw command
        line, so shell metacharacters inside paths (for example a backtick
        command substitution in the source directory name) are executed by
        the shell instead of reaching the ASC compiler as a single literal
        argument.
        """
        cmake_lists = (PROJECT_ROOT / "CMakeLists.txt").read_text()
        blocks = list(_custom_command_blocks(cmake_lists))
        self.assertGreater(len(blocks), 0, "no add_custom_command found")
        for index, block in enumerate(blocks, start=1):
            if "ARGS" in block:
                self.assertIn(
                    "VERBATIM", block,
                    f"add_custom_command block #{index} passes ARGS without VERBATIM; "
                    "shell metacharacters in paths would reach the compiler unescaped",
                )


@unittest.skipUnless(shutil.which("cmake"), "install prefix tests require CMake")
class TestCmakeInstallPrefix(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="opsgnn-prefix-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.source = self.directory / "source"
        self.source.mkdir()
        self.build = self.directory / "build"
        self.cmake = str(Path(shutil.which("cmake")).resolve())
        policy = (PROJECT_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        policy = policy.split("include(CMakePackageConfigHelpers)", 1)[1]
        policy = policy.split("set(OPSGNN_CMAKECONFIG_INSTALL_DIR", 1)[0]
        (self.source / "marker.txt").write_text("installed", encoding="utf-8")
        (self.source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\nproject(PrefixTest LANGUAGES NONE)\n"
            + policy + '\ninstall(FILES marker.txt DESTINATION share)\n', encoding="utf-8")

    def configure_and_install(self, prefix=None):
        command = [self.cmake, "-S", str(self.source), "-B", str(self.build)]
        if prefix is not None:
            command.append(f"-DCMAKE_INSTALL_PREFIX={prefix}")
        subprocess.run(command, check=True, capture_output=True, text=True)
        subprocess.run([self.cmake, "--install", str(self.build)],
                       check=True, capture_output=True, text=True)

    def test_explicit_prefix(self):
        prefix = self.directory / "custom install"
        self.configure_and_install(prefix)
        self.assertEqual((prefix / "share" / "marker.txt").read_text(), "installed")
        self.assertFalse((self.source / "output").exists())

    def test_reconfigure_preserves_and_updates_prefix(self):
        original = self.directory / "original"
        self.configure_and_install(original)
        (original / "share" / "marker.txt").unlink()
        self.configure_and_install()
        self.assertTrue((original / "share" / "marker.txt").is_file())
        updated = self.directory / "updated"
        self.configure_and_install(updated)
        self.assertTrue((updated / "share" / "marker.txt").is_file())

    def test_default_prefix(self):
        self.configure_and_install()
        self.assertTrue((self.source / "output" / "share" / "marker.txt").is_file())


if __name__ == "__main__":
    unittest.main()
