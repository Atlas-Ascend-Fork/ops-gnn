"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
"""
import os
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone

from setuptools import Distribution, find_packages, setup
try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:
    from wheel.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.command.develop import develop
from setuptools.command.editable_wheel import editable_wheel

PACKAGE_VERSION = os.getenv('OPSGNN_BUILD_VERSION') or (
    '0.1.0.dev' + datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d')
)
URL = 'https://gitcode.com/cann/ops-gnn'

BUILD_DOCS = os.getenv('BUILD_DOCS', '0') == '1'


def resolve_build_tag():
    value = os.getenv('OPSGNN_BUILD_TAG', '').strip()
    if not value:
        return ''
    if not re.fullmatch(r'[0-9][0-9A-Za-z_]*', value):
        raise ValueError(
            f'Unsupported OPSGNN_BUILD_TAG: {value}; '
            'must start with a digit and contain only ASCII letters, digits, or underscores'
        )
    return value


TARGET_ARCHS = {'a2': 'dav-2201', 'a3': 'dav-2201', '950': 'dav-3510'}
KERNEL_LABELS = {'a2': 'A2-A3', 'a3': 'A2-A3', '950': '950'}


def resolve_build_targets():
    npu_arch = os.getenv('NPU_ARCH') or os.getenv('TARGET_NPU_ARCH')
    cann_target = os.getenv('CANN_TARGET', '').lower()
    if npu_arch and npu_arch not in TARGET_ARCHS.values():
        raise ValueError(f'Unsupported NPU_ARCH: {npu_arch}')
    if cann_target and cann_target not in TARGET_ARCHS:
        raise ValueError(f'Unsupported CANN_TARGET: {cann_target}; use 950/a2/a3')
    if cann_target and npu_arch and TARGET_ARCHS[cann_target] != npu_arch:
        raise ValueError(f'NPU_ARCH={npu_arch} conflicts with CANN_TARGET={cann_target}')
    if cann_target:
        return (cann_target,)
    if npu_arch == 'dav-3510':
        return ('950',)
    if npu_arch == 'dav-2201':
        # a2 / a3 共享 dav-2201 源码与 A2-A3 产物，默认去重只构建一份
        return ('a2',)
    # 默认全目标：a2 / a3 是同一物理产物 A2-A3，加上 950，共两套原生库
    return ('a2', '950')


def parse_experimental_bool(value):
    if value is None:
        return None
    if value.upper() in ('', '0', 'OFF', 'FALSE', 'NO', 'N', 'IGNORE'):
        return False
    if value == 'NOTFOUND' or value.endswith('-NOTFOUND'):
        return False
    if value.upper() in ('ON', 'TRUE', 'YES', 'Y'):
        return True
    # if(OPSGNN_BUILD_EXPERIMENTAL) treats only the literal '0' as numeric false.
    # Validate numeric spellings without rounding them or accepting unrelated text.
    try:
        if value.lstrip('+-').lower().startswith('0x'):
            float.fromhex(value)
        else:
            float(value)
    except ValueError:
        return None
    except OverflowError:
        pass  # A valid hex number may exceed the host float range.
    return True


def resolve_build_experimental():
    value = os.getenv('OPSGNN_BUILD_EXPERIMENTAL', '').strip()
    enabled = parse_experimental_bool(value or 'ON')
    if enabled is None:
        raise ValueError(f'Unsupported OPSGNN_BUILD_EXPERIMENTAL: {value}')
    return enabled


def read_experimental_manifest(manifest):
    config = {}
    ops = set()
    with open(manifest, encoding='utf-8') as handle:
        for line in handle:
            key, _, value = line.strip().partition('=')
            if key == 'OP':
                ops.add(value)
            else:
                config[key] = value
    return config, ops


def experimental_op_names():
    names = set()
    source_root = os.getenv('OPSGNN_SOURCE_ROOT', '.')
    if os.getenv('OPSGNN_PREBUILT_DIR'):
        source_root = read_cmake_cache(os.environ['OPSGNN_PREBUILT_DIR'])['CMAKE_HOME_DIRECTORY']
    for target in BUILD_TARGETS:
        manifest = os.path.join(source_root, 'output', f'experimental_manifest_{target}.txt')
        config, ops = read_experimental_manifest(manifest)
        if config.get('NPU_ARCH') != TARGET_ARCHS[target] or config.get('CANN_TARGET') != target:
            raise ValueError(f'Experimental manifest target mismatch: {manifest}')
        if not parse_experimental_bool(config.get('OPSGNN_BUILD_EXPERIMENTAL')):
            raise ValueError(f'Experimental manifest is not enabled: {manifest}')
        names.update(ops - {'common'})
    return names


def build_with_cmake(cann_target):
    npu_arch = TARGET_ARCHS[cann_target]
    if 'ASCEND_HOME_PATH' not in os.environ:
        raise EnvironmentError("ASCEND_HOME_PATH environment variable not set. Please source set_env.sh first.")

    jobs = os.getenv('CMAKE_BUILD_PARALLEL_LEVEL') or '4'
    if not jobs.isascii() or not jobs.isdecimal() or jobs.startswith('0'):
        raise ValueError('CMAKE_BUILD_PARALLEL_LEVEL must be a positive integer')

    print(f'NPU 架构: {npu_arch}')
    build_type = os.environ.get('OPSGNN_CMAKE_BUILD_TYPE', 'Release')
    print(f'构建类型: {build_type}')
    cmake_build_dir = f'build/cmake_python_{cann_target}'
    # 删除 CMakeCache.txt，避免 pip 拷贝源码到临时目录后
    # cmake 检测到缓存的源路径与当前路径不一致而报错
    cache_file = os.path.join(cmake_build_dir, 'CMakeCache.txt')
    if os.path.exists(cache_file):
        os.remove(cache_file)
    os.makedirs(cmake_build_dir, exist_ok=True)
    
    cmake_cmd = [
        'cmake',
        '-DWITH_PYTHON=ON',
        '-DOPSGNN_BUILD_WHEEL=OFF',
        f'-DOPSGNN_BUILD_EXPERIMENTAL={"ON" if BUILD_EXPERIMENTAL else "OFF"}',
        f'-DCMAKE_BUILD_TYPE={build_type}',
        f'-DNPU_ARCH={npu_arch}',
        f'-DCANN_TARGET={cann_target}',
        '-S', '.',
        '-B', cmake_build_dir,
    ]
    
    print(f'Running CMake: {" ".join(cmake_cmd)}')
    subprocess.run(cmake_cmd, check=True)
    
    build_cmd = ['cmake', '--build', cmake_build_dir, '--parallel', jobs]
    print(f'Running CMake build: {" ".join(build_cmd)}')
    subprocess.run(build_cmd, check=True)
    
    npu_kernel_lib = os.path.join('output', 'kernel', f'libopsgnn_npu_kernel-{KERNEL_LABELS[cann_target]}.so')
    if os.path.exists(npu_kernel_lib):
        print(f'NPU kernel library generated at: {npu_kernel_lib}')
    
    pybind_lib = os.path.join(cmake_build_dir, 'lib_pybind.so')
    if os.path.exists(pybind_lib):
        pybind_dest = os.path.join('python', 'ops_gnn', KERNEL_LABELS[cann_target], '_pybind.so')
        os.makedirs(os.path.dirname(pybind_dest), exist_ok=True)
        shutil.copy2(pybind_lib, pybind_dest)
        print(f'Copied _pybind.so to: {pybind_dest}')


def read_cmake_cache(build_dir):
    with open(os.path.join(build_dir, 'CMakeCache.txt'), encoding='utf-8') as cache_file:
        cache = {}
        for line in cache_file:
            if line.startswith(('#', '//')) or '=' not in line:
                continue
            key, value = line.strip().split('=', 1)
            cache[key.split(':', 1)[0]] = value
    return cache


def reuse_cmake_libraries(build_dir):
    cache = read_cmake_cache(build_dir)
    expected = {
        'NPU_ARCH': TARGET_ARCHS[BUILD_TARGETS[0]],
        'CANN_TARGET': BUILD_TARGETS[0],
    }
    for key, value in expected.items():
        if cache.get(key) != value:
            raise ValueError(f'Prebuilt CMake {key} does not match this wheel build')
    if parse_experimental_bool(cache.get('OPSGNN_BUILD_EXPERIMENTAL')) != BUILD_EXPERIMENTAL:
        raise ValueError('Prebuilt CMake OPSGNN_BUILD_EXPERIMENTAL does not match this wheel build')
    source_dir = cache.get('CMAKE_HOME_DIRECTORY')
    if not source_dir or not os.path.isdir(source_dir):
        raise ValueError('Prebuilt CMake source directory is missing or unavailable')
    # Older pip versions package a temporary source copy. Read native artifacts
    # from the original CMake source/build directories instead of the copy.
    label = KERNEL_LABELS[BUILD_TARGETS[0]]
    destination = os.path.join('python', 'ops_gnn', label)
    os.makedirs(destination, exist_ok=True)
    kernel_filename = f'libopsgnn_npu_kernel-{KERNEL_LABELS[BUILD_TARGETS[0]]}.so'
    libraries = (
        (os.path.join(build_dir, 'lib_pybind.so'), '_pybind.so'),
        (os.path.join(source_dir, 'output', 'kernel', kernel_filename), kernel_filename),
    )
    for source, filename in libraries:
        shutil.copy2(source, os.path.join(destination, filename))
    print(f'Reusing native libraries from: {build_dir}')


def prepare_native_libraries():
    prebuilt_root = os.getenv('OPSGNN_PREBUILT_ROOT')
    if prebuilt_root:
        for target in BUILD_TARGETS:
            label = KERNEL_LABELS[target]
            destination = os.path.join('python', 'ops_gnn', label)
            os.makedirs(destination, exist_ok=True)
            libraries = (
                (os.path.join(prebuilt_root, f'variant_{target}', 'lib_pybind.so'), '_pybind.so'),
                (os.path.join(os.getenv('OPSGNN_SOURCE_ROOT', '.'), 'output', 'kernel',
                              f'libopsgnn_npu_kernel-{KERNEL_LABELS[target]}.so'),
                 f'libopsgnn_npu_kernel-{KERNEL_LABELS[target]}.so'),
            )
            for source, filename in libraries:
                shutil.copy2(source, os.path.join(destination, filename))
    prebuilt_dir = os.getenv('OPSGNN_PREBUILT_DIR')
    if prebuilt_dir:
        reuse_cmake_libraries(prebuilt_dir)
    elif not prebuilt_root:
        for target in BUILD_TARGETS:
            build_with_cmake(target)


BUILD_TARGETS = resolve_build_targets()
BUILD_EXPERIMENTAL = resolve_build_experimental()
BUILD_TAG = resolve_build_tag()

if not BUILD_DOCS:
    prepare_native_libraries()

# experimental Python 包：OFF 时不安装，ON 时安装各 variant 编入算子的并集。
EXPERIMENTAL_PACKAGES = []
EXPERIMENTAL_PACKAGE_DIR = {}
if BUILD_EXPERIMENTAL:
    EXPERIMENTAL_PACKAGES.append('ops_gnn.experimental')
    EXPERIMENTAL_PACKAGE_DIR['ops_gnn.experimental'] = 'experimental'
    if BUILD_DOCS:
        # Documentation metadata does not build native libraries or produce manifests.
        op_names = {name.split('.')[0] for name in find_packages('experimental')}
    else:
        op_names = experimental_op_names()
    if os.path.isfile('experimental/common/__init__.py'):
        op_names.add('common')
    for op_name in sorted(op_names):
        op_dir = os.path.join('experimental', op_name)
        EXPERIMENTAL_PACKAGES.append(f'ops_gnn.experimental.{op_name}')
        EXPERIMENTAL_PACKAGE_DIR[f'ops_gnn.experimental.{op_name}'] = op_dir
        EXPERIMENTAL_PACKAGES.extend(
            f'ops_gnn.experimental.{op_name}.{name}' for name in find_packages(op_dir))


class CannBdistWheel(bdist_wheel):
    def finalize_options(self):
        if self.build_number is None and BUILD_TAG:
            self.build_number = BUILD_TAG
        super().finalize_options()


class CannEditableWheel(editable_wheel):
    def run(self):
        # Package the already compiled libraries before creating the editable wheel.
        wheel_command = self.reinitialize_command('bdist_wheel')
        wheel_command.dist_dir = os.path.abspath(os.path.join('output', 'whl'))
        self.run_command('bdist_wheel')
        super().run()


class CannDevelop(develop):
    def run(self):
        # pip versions before PEP 660 use setup.py develop for editable installs.
        wheel_command = self.reinitialize_command('bdist_wheel')
        wheel_command.dist_dir = os.path.abspath(os.path.join('output', 'whl'))
        self.run_command('bdist_wheel')
        super().run()


class CustomBuildPy(build_py):
    def run(self):
        # A previous build may have populated other device directories.
        for label in ('A2', 'A3', 'A2-A3', '950'):
            shutil.rmtree(os.path.join(self.build_lib, 'ops_gnn', label), ignore_errors=True)
        # Selected targets may have changed since the previous ON build.
        shutil.rmtree(os.path.join(self.build_lib, 'ops_gnn', 'experimental'), ignore_errors=True)
        build_py.run(self)
        for label in ('A2', 'A3', 'A2-A3', '950'):
            if label not in {KERNEL_LABELS[target] for target in BUILD_TARGETS}:
                shutil.rmtree(os.path.join(self.build_lib, 'ops_gnn', label), ignore_errors=True)

        if not BUILD_EXPERIMENTAL:
            shutil.rmtree(os.path.join(self.build_lib, 'ops_gnn', 'experimental'),
                          ignore_errors=True)

        for target in BUILD_TARGETS:
            label = KERNEL_LABELS[target]
            for library_name in ('_pybind.so', f'libopsgnn_npu_kernel-{KERNEL_LABELS[target]}.so'):
                library_src = os.path.join('python', 'ops_gnn', label, library_name)
                library_dest = os.path.join(self.build_lib, 'ops_gnn', label, library_name)
                os.makedirs(os.path.dirname(library_dest), exist_ok=True)
                shutil.copy2(library_src, library_dest)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(
    name='ops-gnn',
    version=PACKAGE_VERSION,
    license='CANN Open Software License Agreement Version 2.0',
    url=URL,
    download_url=f'{URL}/archive/{PACKAGE_VERSION}.tar.gz',
    python_requires='>=3.9',
    ext_modules=[],
    distclass=BinaryDistribution,
    cmdclass={
        'bdist_wheel': CannBdistWheel,
        'build_py': CustomBuildPy,
        'editable_wheel': CannEditableWheel,
        'develop': CannDevelop,
    },
    packages=find_packages('python') + EXPERIMENTAL_PACKAGES,
    package_dir={'': 'python', **EXPERIMENTAL_PACKAGE_DIR},
    # Unselected operator directories in the sdist are not root package data.
    exclude_package_data={'ops_gnn.experimental': ['*']},
    package_data={'ops_gnn': [
        f'{KERNEL_LABELS[target]}/{filename}'
        for target in BUILD_TARGETS
        for filename in ('_pybind.so', f'libopsgnn_npu_kernel-{KERNEL_LABELS[target]}.so')
    ]},
    include_package_data=True,
)
