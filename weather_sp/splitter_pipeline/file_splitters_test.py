# Copyright 2021 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import shutil
from collections import defaultdict

import h5py
import numpy as np
import pygrib
import pytest
import xarray as xr
from unittest.mock import patch

import weather_sp
from .file_name_utils import OutFileInfo
from .file_name_utils import get_output_file_info
from .file_splitters import (
    DrySplitter,
    GribSplitter,
    GribSplitterV2,
    NetCdfSplitter,
    get_splitter,
)


@pytest.fixture()
def data_dir():
    data_dir = f'{next(iter(weather_sp.__path__))}/test_data'
    yield data_dir
    split_dir = f'{data_dir}/split_files/'
    if os.path.exists(split_dir):
        shutil.rmtree(split_dir)


@pytest.fixture(params=[GribSplitter, GribSplitterV2])
def grib_splitter(request):
    return request.param


class TestGetSplitter:

    def test_get_splitter_grib(self, data_dir):
        splitter = get_splitter(f'{data_dir}/era5_sample.grib',
                                OutFileInfo(
                                    file_name_template='some_out_{split}',
                                    ending='.grib',
                                    formatting='',
                                    template_folders=[]),
                                dry_run=False)
        assert isinstance(splitter, GribSplitter)

    def test_get_splitter_nc(self, data_dir):
        splitter = get_splitter(f'{data_dir}/era5_sample.nc',
                                OutFileInfo(
                                    file_name_template='some_out_{split}',
                                    ending='.nc',
                                    formatting='',
                                    template_folders=[]),
                                dry_run=False)

        assert isinstance(splitter, NetCdfSplitter)

    def test_get_splitter_undetermined_grib(self, data_dir):
        splitter = get_splitter(f'{data_dir}/era5_sample_grib',
                                OutFileInfo(
                                    file_name_template='some_out_{split}',
                                    ending='',
                                    formatting='',
                                    template_folders=[]),
                                dry_run=False)
        assert isinstance(splitter, GribSplitter)

    def test_get_splitter_dryrun(self):
        splitter = get_splitter('some/file/path/data.grib',
                                OutFileInfo(
                                    file_name_template='some_out_{split}',
                                    ending='.grib',
                                    formatting='',
                                    template_folders=[]),
                                dry_run=True)
        assert isinstance(splitter, DrySplitter)


class TestGribSplitter:
    def test_get_output_file_path(self, grib_splitter):
        splitter = grib_splitter(
            'path/to/input',
            OutFileInfo(
                file_name_template='path/output/file.{typeOfLevel}_{shortName}',
                ending='.grib',
                formatting='',
                template_folders=[])
        )
        out = splitter.output_info.formatted_output_path(
            {'typeOfLevel': 'surface', 'shortName': 'cc'})
        assert out == 'path/output/file.surface_cc.grib'

    def test_split_data_with_filter(self, data_dir):
        input_path = f'{data_dir}/era5_sample.grib'
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = GribSplitterV2(
            input_path,
            OutFileInfo(
                output_base,
                formatting='_{typeOfLevel}_{shortName}',
                ending='.grib',
                template_folders=[]),
            grib_filter_expression="typeOfLevel=isobaricInhPa,level=200"
        )
        splitter.split_data()
        assert os.path.exists(f'{data_dir}/split_files/') is True

        short_names = ['d', 'cc', 'z', 'r']
        input_data = defaultdict(list)
        split_data = defaultdict(list)

        input_grbs = pygrib.open(input_path)
        for grb in input_grbs:
            if grb.typeOfLevel == 'isobaricInhPa' and grb.level == 200:
                input_data[grb.shortName].append(grb.values)

        for sn in short_names:
            split_file = f'{data_dir}/split_files/era5_sample_isobaricInhPa_{sn}.grib'
            split_grbs = pygrib.open(split_file)
            for grb in split_grbs:
                split_data[sn].append(grb.values)

        for sn in short_names:
            orig = np.array(input_data[sn])
            split = np.array(split_data[sn])
            assert orig.shape == split.shape
            np.testing.assert_allclose(orig, split)

    def test_split_data(self, data_dir, grib_splitter):
        input_path = f'{data_dir}/era5_sample.grib'
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = grib_splitter(
            input_path,
            OutFileInfo(
                output_base,
                formatting='_{typeOfLevel}_{shortName}',
                ending='.grib',
                template_folders=[])
        )
        splitter.split_data()
        assert os.path.exists(f'{data_dir}/split_files/') is True

        short_names = ['z', 'r', 'cc', 'd']
        input_data = defaultdict(list)
        split_data = defaultdict(list)

        input_grbs = pygrib.open(input_path)
        for grb in input_grbs:
            input_data[grb.shortName].append(grb.values)

        for sn in short_names:
            split_file = f'{data_dir}/split_files/era5_sample_isobaricInhPa_{sn}.grib'
            split_grbs = pygrib.open(split_file)
            for grb in split_grbs:
                split_data[sn].append(grb.values)

        for sn in short_names:
            orig = np.array(input_data[sn])
            split = np.array(split_data[sn])
            assert orig.shape == split.shape
            np.testing.assert_allclose(orig, split)

    def test_skips_existing_split(self, data_dir, grib_splitter):
        input_path = f'{data_dir}/era5_sample.grib'
        splitter = grib_splitter(
            input_path,
            OutFileInfo(f'{data_dir}/split_files/era5_sample',
                        formatting='_{typeOfLevel}_{shortName}',
                        ending='.grib',
                        template_folders=[])
        )
        assert not splitter.should_skip()
        splitter.split_data()
        assert os.path.exists(f'{data_dir}/split_files/')
        assert splitter.should_skip()

    def test_splits_only_missing_files(self, data_dir, grib_splitter):
        input_path = os.path.join(data_dir, 'era5_sample.grib')
        split_dir = os.path.join(data_dir, 'split_files')
        out_file_prefix = os.path.join(split_dir, 'era5_sample')
        splitter = grib_splitter(
            input_path,
            OutFileInfo(
                out_file_prefix,
                formatting='_{typeOfLevel}_{shortName}',
                ending='.grib',
                template_folders=[])
        )
        splitter.split_data()
        assert os.path.exists(split_dir)

        original_mtimes = {
            f: os.path.getmtime(os.path.join(split_dir, f))
            for f in os.listdir(split_dir)
        }

        missing_file = 'era5_sample_isobaricInhPa_z.grib'
        missing_file_path = os.path.join(split_dir, missing_file)
        os.remove(missing_file_path)

        splitter.split_data()

        assert os.path.exists(missing_file_path)
        for fname, orig_mtime in original_mtimes.items():
            if fname == missing_file:
                continue
            assert os.path.getmtime(os.path.join(split_dir, fname)) == orig_mtime

    @patch('weather_sp.splitter_pipeline.file_splitters.FileSplitter.should_skip_file')
    def test_skips_existing_split_with_filter(self, mock_should_skip_file, data_dir):
        input_path = f'{data_dir}/era5_sample.grib'
        splitter = GribSplitterV2(
            input_path,
            OutFileInfo(f'{data_dir}/split_files/era5_sample',
                        formatting='_{typeOfLevel}_{shortName}',
                        ending='.grib',
                        template_folders=[]),
            grib_filter_expression="typeOfLevel=isobaricInhPa,level=200"
        )
        splitter.split_data()
        assert mock_should_skip_file.call_count == 8

    def test_does_not_skip__if_forced(self, data_dir, grib_splitter):
        input_path = f'{data_dir}/era5_sample.grib'
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = grib_splitter(
            input_path,
            OutFileInfo(
                output_base,
                formatting='_{levelType}_{shortName}',
                ending='.grib',
                template_folders=[]),
            force_split=True
        )
        assert not splitter.should_skip()
        splitter.split_data()
        assert os.path.exists(f'{data_dir}/split_files/')
        assert not splitter.should_skip()

    @pytest.mark.limit_memory('30 MB')
    def test_split__fits_memory_bounds(self, data_dir, grib_splitter):
        input_path = f'{data_dir}/era5_sample.grib'
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = grib_splitter(
            input_path,
            OutFileInfo(
                output_base,
                formatting='_{typeOfLevel}_{shortName}',
                ending='.grib',
                template_folders=[])
        )
        splitter.split_data()

    def test_should_skip_dynamic_datetime_templates(self, data_dir, grib_splitter):
        input_path = f'{data_dir}/era5_sample.grib'
        for pattern in [
            f'{data_dir}/split_files/weather_{{date:%Y%m%d_%H%M}}.grib',
            f'{data_dir}/split_files/{{datetime.strptime(f"{{time}}", "%H%M").strftime("%H:%M:%S")}}.grib',
        ]:
            splitter = grib_splitter(
                input_path,
                OutFileInfo(pattern, formatting='', ending='', template_folders=[])
            )
            assert splitter.should_skip() is False

    def test_split_data_datetime_format_spec_grib_v1(self, data_dir):
        input_path = f'{data_dir}/era5_sample.grib'
        pattern = f'{data_dir}/split_files/weather_{{date:%Y%m%d_%H%M}}.grib'
        splitter = GribSplitter(
            input_path,
            get_output_file_info(filename=input_path, out_pattern=pattern)
        )
        splitter.split_data()
        expected = f'{data_dir}/split_files/weather_20170102_0000.grib'
        assert os.path.exists(expected)

    def test_split_data_datetime_strptime_grib_v1(self, data_dir):
        input_path = f'{data_dir}/era5_sample.grib'
        pattern = (
            f'{data_dir}/split_files/'
            'test-file_{date}-{datetime.strptime(f"{time}", "%H%M").strftime("%H:%M:%S")}.grib'
        )
        splitter = GribSplitter(
            input_path,
            get_output_file_info(filename=input_path, out_pattern=pattern)
        )
        splitter.split_data()
        expected = f'{data_dir}/split_files/test-file_20170102-00:00:00.grib'
        assert os.path.exists(expected)

    @pytest.mark.parametrize(
        'pattern_template,grib_get_output,expected_raw_arg,expected_rel_file',
        [
            (
                '{out_dir}/weather_{{date:%Y%m%d_%H%M}}.grib',
                b'20170102\n',
                '[date:s]',
                'weather_20170102_0000.grib',
            ),
            (
                '{out_dir}/test-file_{{date}}-{{datetime.strptime(f"{{time}}", "%H%M").strftime("%H:%M:%S")}}.grib',
                b'20170102 1200\n',
                '[date:s]DELIMITER[time:s]',
                'test-file_20170102-12:00:00.grib',
            ),
            (
                '{out_dir}/{{date:%Y}}/{{date:%m}}/weather_{{date:%Y%m%d}}.grib',
                b'20170102\n',
                '[date:s]',
                '2017/01/weather_20170102.grib',
            ),
        ],
    )
    def test_grib_splitter_v2_datetime_templates(
        self,
        data_dir,
        pattern_template,
        grib_get_output,
        expected_raw_arg,
        expected_rel_file,
    ):
        input_path = f'{data_dir}/era5_sample.grib'
        out_dir = f'{data_dir}/split_files'
        pattern = pattern_template.format(out_dir=out_dir)
        splitter = GribSplitterV2(
            input_path,
            get_output_file_info(filename=input_path, out_pattern=pattern),
        )
        uploaded_files = []

        def fake_which(cmd):
            return f'/usr/bin/{cmd}'

        def fake_run(args, check=True):
            # Ensure literal Python datetime expressions are never passed to grib_copy.
            dest = args[-1]
            assert '{' not in dest and '}' not in dest
            assert os.path.basename(dest) == expected_raw_arg
            raw_name = grib_get_output.decode('utf-8').strip().replace(' ', 'DELIMITER')
            with open(os.path.join(os.path.dirname(dest), raw_name), 'wb') as f:
                f.write(b'GRIB')

        def fake_copy_dir(src, dst):
            assert dst == out_dir
            for root, _, files in os.walk(src):
                for name in files:
                    rel = os.path.relpath(os.path.join(root, name), src)
                    uploaded_files.append(rel.replace(os.sep, '/'))

        with patch('weather_sp.splitter_pipeline.file_splitters.shutil.which', side_effect=fake_which), \
                patch('weather_sp.splitter_pipeline.file_splitters.subprocess.Popen'), \
                patch('weather_sp.splitter_pipeline.file_splitters.subprocess.check_output',
                      return_value=grib_get_output), \
                patch('weather_sp.splitter_pipeline.file_splitters.subprocess.run', side_effect=fake_run), \
                patch('weather_sp.splitter_pipeline.file_splitters.copy_dir', side_effect=fake_copy_dir):
            splitter.split_data()

        assert uploaded_files == [expected_rel_file]

    def test_grib_splitter_v2_datetime_template_empty_prefix(self, data_dir):
        input_path = f'{data_dir}/era5_sample.grib'
        pattern = '{datetime.strptime(f"{time}", "%H%M").strftime("%H:%M:%S")}.grib'
        splitter = GribSplitterV2(
            input_path,
            get_output_file_info(filename=input_path, out_pattern=pattern),
        )
        uploaded_files = []

        def fake_which(cmd):
            return f'/usr/bin/{cmd}'

        def fake_run(args, check=True):
            dest = args[-1]
            assert '{' not in dest and '}' not in dest
            assert os.path.basename(dest) == '[time:s]'
            with open(os.path.join(os.path.dirname(dest), '1200'), 'wb') as f:
                f.write(b'GRIB')

        def fake_copy_dir(src, dst):
            assert dst == '.'
            for root, _, files in os.walk(src):
                for name in files:
                    uploaded_files.append(os.path.relpath(os.path.join(root, name), src))

        with patch('weather_sp.splitter_pipeline.file_splitters.shutil.which', side_effect=fake_which), \
                patch('weather_sp.splitter_pipeline.file_splitters.subprocess.Popen'), \
                patch('weather_sp.splitter_pipeline.file_splitters.subprocess.check_output',
                      return_value=b'1200\n'), \
                patch('weather_sp.splitter_pipeline.file_splitters.subprocess.run', side_effect=fake_run), \
                patch('weather_sp.splitter_pipeline.file_splitters.copy_dir', side_effect=fake_copy_dir):
            splitter.split_data()

        assert uploaded_files == ['12:00:00.grib']


class TestNetCdfSplitter:

    def test_get_output_file_path(self):
        splitter = NetCdfSplitter(
            'path/to/input',
            OutFileInfo('path/output/file_{variable}',
                        ending='.nc',
                        formatting='',
                        template_folders=[]))
        out = splitter.output_info.formatted_output_path({'variable': 'cc'})
        assert out == 'path/output/file_cc.nc'

    def test_split_data(self, data_dir):
        input_path = f'{data_dir}/era5_sample.nc'
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = NetCdfSplitter(
            input_path,
            OutFileInfo(output_base,
                        formatting='_{time}_{variable}',
                        ending='.nc',
                        template_folders=[]))

        splitter.split_data()
        assert os.path.exists(f'{data_dir}/split_files/')
        input_data = xr.open_dataset(input_path, engine='netcdf4')
        for time in ['2015-01-15T00:00', '2015-01-15T06:00', '2015-01-15T12:00', '2015-01-15T18:00']:
            expect = input_data.sel(time=time)
            for sn in ['d', 'cc', 'z']:
                split_file = f'{data_dir}/split_files/era5_sample_{time}_{sn}.nc'
                split_data = xr.open_dataset(split_file, engine='netcdf4')
                xr.testing.assert_allclose(expect[sn], split_data[sn])

    def test_split_data__not_in_dims_raises(self, data_dir):
        input_path = f'{data_dir}/era5_sample.nc'
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = NetCdfSplitter(input_path,
                                  OutFileInfo(output_base,
                                              formatting='_{level}',
                                              ending='.nc',
                                              template_folders=[]))
        with pytest.raises(ValueError):
            splitter.split_data()

    def test_split_data__unsupported_dim_raises(self, data_dir):
        input_path = f'{data_dir}/era5_sample.nc'
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = NetCdfSplitter(input_path,
                                  OutFileInfo(output_base,
                                              formatting='_{longitude}',
                                              ending='.nc',
                                              template_folders=[]))
        with pytest.raises(ValueError):
            splitter.split_data()

    def test_skips_existing_split(self, data_dir):
        input_path = f'{data_dir}/era5_sample.nc'
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = NetCdfSplitter(input_path,
                                  OutFileInfo(output_base,
                                              formatting='_{variable}',
                                              ending='.nc',
                                              template_folders=[]))
        assert not splitter.should_skip()
        splitter.split_data()
        assert os.path.exists(f'{data_dir}/split_files/')
        assert splitter.should_skip()

    def test_splits_only_missing_files(self, data_dir):
        input_path = os.path.join(data_dir, 'era5_sample.nc')
        split_dir = os.path.join(data_dir, 'split_files')
        out_file_prefix = os.path.join(split_dir, 'era5_sample')
        splitter = NetCdfSplitter(
            input_path,
            OutFileInfo(out_file_prefix,
                        formatting='_{time}_{variable}',
                        ending='.nc',
                        template_folders=[]))
        splitter.split_data()
        assert os.path.exists(split_dir)

        original_mtimes = {
            f: os.path.getmtime(os.path.join(split_dir, f))
            for f in os.listdir(split_dir)
        }

        missing_file = 'era5_sample_2015-01-15T00:00_z.nc'
        missing_file_path = os.path.join(split_dir, missing_file)
        os.remove(missing_file_path)

        splitter.split_data()

        assert os.path.exists(missing_file_path)
        for fname, orig_mtime in original_mtimes.items():
            if fname == missing_file:
                continue
            assert os.path.getmtime(os.path.join(split_dir, fname)) == orig_mtime

    def test_does_not_skip__if_forced(self, data_dir):
        input_path = f'{data_dir}/era5_sample.nc'
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = NetCdfSplitter(input_path,
                                  OutFileInfo(
                                      output_base,
                                      formatting='_{variable}',
                                      ending='.nc',
                                      template_folders=[]),
                                  force_split=True)
        assert not splitter.should_skip()
        splitter.split_data()
        assert os.path.exists(f'{data_dir}/split_files/')
        assert not splitter.should_skip()

    @pytest.mark.limit_memory('25 MB')
    def test_split_data__fits_memory_bounds(self, data_dir):
        input_path = f'{data_dir}/era5_sample.nc'
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = NetCdfSplitter(
            input_path,
            OutFileInfo(output_base,
                        formatting='_{time}_{variable}',
                        ending='.nc',
                        template_folders=[]))

        splitter.split_data()

    def test_split_data__is_netcdf4(self, data_dir):
        input_path = f'{data_dir}/era5_sample.nc'
        assert not h5py.is_hdf5(input_path)
        output_base = f'{data_dir}/split_files/era5_sample'
        splitter = NetCdfSplitter(
            input_path,
            OutFileInfo(output_base,
                        formatting='_{time}_{variable}',
                        ending='.nc',
                        template_folders=[]))

        splitter.split_data()
        assert os.path.exists(f'{data_dir}/split_files/')
        for time in ['2015-01-15T00:00', '2015-01-15T06:00', '2015-01-15T12:00', '2015-01-15T18:00']:
            for sn in ['d', 'cc', 'z']:
                split_file = f'{data_dir}/split_files/era5_sample_{time}_{sn}.nc'
                assert h5py.is_hdf5(split_file)


class TestDrySplitter:

    def test_path_with_output_pattern(self):
        input_path = 'a/b/c/d/file.nc'
        out_pattern = 'gs://my_bucket/splits/{2}-{1}-{0}_old_data.{variable}.cd'
        out_info = get_output_file_info(
            filename=input_path, out_pattern=out_pattern)
        splitter = DrySplitter(input_path, out_info)
        keys = splitter._get_keys()
        assert keys == {'variable': 'variable'}
        out_file = splitter.output_info.formatted_output_path(keys)
        assert out_file == 'gs://my_bucket/splits/c-d-file_old_data.variable.cd'

    def test_path_with_output_pattern_no_formatting(self):
        # OutFileInfo using pattern but without any formatting marks.
        splitter = DrySplitter("input_path/file.grib",
                               OutFileInfo("some/out/no/formatting",
                                           formatting='',
                                           ending='',
                                           template_folders=[]))
        with pytest.raises(ValueError):
            splitter.split_data()

    def test_path_with_datetime_templates(self):
        for pattern in [
            'gs://my_bucket/splits/weather_{date:%Y%m%d_%H%M}.grib',
            'gs://my_bucket/splits/{datetime.strptime(f"{time}", "%H%M").strftime("%H:%M:%S")}.grib',
        ]:
            out_info = get_output_file_info(filename='a/b/file.grib', out_pattern=pattern)
            splitter = DrySplitter('a/b/file.grib', out_info)
            splitter.split_data()
