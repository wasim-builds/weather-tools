# Copyright 2022 Google LLC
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

import datetime
import unittest

from .file_name_utils import get_output_file_info, OutFileInfo


class FileNameUtilsTest(unittest.TestCase):

    def test_get_output_file_info_pattern(self):
        actual = get_output_file_info(filename='gs://my_bucket/data_to_split/2020/01/21.nc',
                                      out_pattern='gs://my_bucket/splits/{2}-{1}-{0}_old_data.{variable}',
                                      out_dir='',
                                      input_base_dir='ignored')
        expected = OutFileInfo(
            file_name_template='gs://my_bucket/splits/{2}-{1}-{0}_old_data.{variable}',
            template_folders=['21', '01', '2020',
                              'data_to_split', 'my_bucket', 'gs:'],
            ending='',
            formatting='')
        self.assertEqual(actual, expected)

    def test_get_output_file_info_dir(self):
        actual = get_output_file_info(filename='gs://my_bucket/data_to_split/2020/01/21.nc',
                                      out_pattern='',
                                      out_dir='gs://my_bucket/splits/',
                                      input_base_dir='gs://my_bucket/data_to_split/',
                                      formatting='_{foo}')
        expected = OutFileInfo(
            file_name_template='gs://my_bucket/splits/2020/01/21',
            template_folders=[],
            ending='.nc',
            formatting='_{foo}')
        self.assertEqual(actual, expected)

    def test_get_output_file_info_no_fileending(self):
        actual = get_output_file_info(filename='gs://my_bucket/data_to_split/2020/01/21',
                                      out_pattern='gs://my_bucket/splits/{2}-{1}-{0}_old_data.',
                                      out_dir='',
                                      input_base_dir='ignored')
        expected = OutFileInfo(
            file_name_template='gs://my_bucket/splits/{2}-{1}-{0}_old_data.',
            template_folders=['21', '01', '2020',
                              'data_to_split', 'my_bucket', 'gs:'],
            ending='',
            formatting='')
        self.assertEqual(actual, expected)

    def test_get_output_file_info_filecontainsdots(self):
        actual = get_output_file_info(filename='gs://my_bucket/data_to_split/2020/01/21.T00z.stuff',
                                      out_dir='gs://my_bucket/splits/',
                                      input_base_dir='gs://my_bucket/data_to_split/',
                                      formatting='.{foo}')
        expected = OutFileInfo(
            file_name_template='gs://my_bucket/splits/2020/01/21.T00z.stuff',
            template_folders=[],
            ending='',
            formatting='.{foo}')
        self.assertEqual(actual, expected)

    def test_get_output_file_info_dir_no_formatting(self):
        with self.assertRaises(ValueError):
            get_output_file_info(filename='gs://my_bucket/data_to_split/2020/01/21.nc',
                                 out_pattern='',
                                 out_dir='gs://my_bucket/splits/',
                                 input_base_dir='gs://my_bucket/data_to_split/')

    def test_output_pattern_ignores_formatting(self):
        actual = get_output_file_info(filename='gs://my_bucket/data_to_split/2020/01/21.nc',
                                      out_pattern='gs://my_bucket/splits/{2}-{1}-{0}_old_data.{variable}',
                                      out_dir=None,
                                      input_base_dir='ignored',
                                      formatting='_{time}_{level}hPa')
        expected = OutFileInfo(
            file_name_template='gs://my_bucket/splits/{2}-{1}-{0}_old_data.{variable}',
            template_folders=['21', '01', '2020',
                              'data_to_split', 'my_bucket', 'gs:'],
            ending='',
            formatting='')
        self.assertEqual(actual, expected)

    def test_split_dims(self):
        actual = get_output_file_info(filename='gs://my_bucket/data_to_split/2020/01/21.nc',
                                      out_pattern='gs://my_bucket/splits/{2}-{1}-{0}_old_data.{variable}',
                                      out_dir=None,
                                      input_base_dir='ignored')
        self.assertEqual(actual.split_dims(), ['variable'])

    def test_split_dims_with_datetime(self):
        actual = get_output_file_info(filename='gs://my_bucket/data_to_split/20200121.nc',
                                      out_pattern=(
                                          'gs://my_bucket/splits/'
                                          '{datetime.datetime.strptime(time, "%Y-%m").strftime("%Y")}'
                                          '_{variable}.nc'
                                      ),
                                      out_dir=None,
                                      input_base_dir='ignored')
        self.assertEqual(actual.split_dims(), ['time', 'variable'])

    def test_formatted_output_path_datetime(self):
        file_info = get_output_file_info(
            filename='gs://my_bucket/data/20200121.nc',
            out_pattern=(
                'gs://my_bucket/splits/'
                '{datetime.datetime.strptime(time, "%Y-%m-%dT%H:%M:%S").strftime("%Y%m%d")}'
                '_{variable}.nc'
            ),
            out_dir=None,
            input_base_dir='ignored'
        )
        splits = {'time': '2020-01-21T00:00:00', 'variable': 'temperature'}
        actual = file_info.formatted_output_path(splits)
        self.assertEqual(actual, 'gs://my_bucket/splits/20200121_temperature.nc')

    def test_formatted_output_path_quotes(self):
        splits = {'time': '2020-01-21', 'variable': 'temperature'}

        # single quotes
        file_info = get_output_file_info(filename='gs://my_bucket/data/20200121.nc',
                                         out_pattern="gs://my_bucket/splits/'{variable}'_{time}.nc",
                                         out_dir=None,
                                         input_base_dir='ignored')
        self.assertEqual(file_info.formatted_output_path(splits), "gs://my_bucket/splits/'temperature'_2020-01-21.nc")

        # double quotes
        file_info = get_output_file_info(filename='gs://my_bucket/data/20200121.nc',
                                         out_pattern='gs://my_bucket/splits/"{variable}"_{time}.nc',
                                         out_dir=None,
                                         input_base_dir='ignored')
        self.assertEqual(file_info.formatted_output_path(splits), 'gs://my_bucket/splits/"temperature"_2020-01-21.nc')

        # no quotes
        file_info = get_output_file_info(filename='gs://my_bucket/data/20200121.nc',
                                         out_pattern='gs://my_bucket/splits/{variable}_{time}.nc',
                                         out_dir=None,
                                         input_base_dir='ignored')
        self.assertEqual(file_info.formatted_output_path(splits), 'gs://my_bucket/splits/temperature_2020-01-21.nc')

    def test_formatted_output_path_datetime_wildcard_fallback(self):
        """When wildcard values are used with datetime templates, the eval fallback
        should not crash and should return a path with datetime expressions as
        literal text."""
        file_info = get_output_file_info(
            filename='gs://my_bucket/data/20200121.nc',
            out_pattern=(
                'gs://my_bucket/splits/'
                '{datetime.datetime.strptime(time, "%Y-%m-%dT%H:%M:%S").strftime("%Y%m%d")}'
                '_{variable}.nc'
            ),
            out_dir=None,
            input_base_dir='ignored'
        )
        splits = {'time': '*', 'variable': '*'}
        actual = file_info.formatted_output_path(splits)
        self.assertIn('*', actual)
        self.assertIn('{datetime', actual)

    def test_formatted_output_path_datetime_format_spec(self):
        # datetime object
        file_info = get_output_file_info(
            filename='gs://my_bucket/data/20200101.grib',
            out_pattern='gs://my_bucket/splits/weather_{date:%Y%m%d_%H%M}.grib',
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertEqual(file_info.split_dims(), ['date'])
        self.assertEqual(
            file_info.formatted_output_path({'date': datetime.datetime(2020, 1, 1, 12, 30)}),
            'gs://my_bucket/splits/weather_20200101_1230.grib'
        )
        # string YYYYMMDD (grib_get)
        self.assertEqual(
            file_info.formatted_output_path({'date': '20200101'}),
            'gs://my_bucket/splits/weather_20200101_0000.grib'
        )
        # int YYYYMMDD (pygrib)
        self.assertEqual(
            file_info.formatted_output_path({'date': 20200101}),
            'gs://my_bucket/splits/weather_20200101_0000.grib'
        )
        # ISO string
        self.assertEqual(
            file_info.formatted_output_path({'date': '2020-01-01T12:30:00'}),
            'gs://my_bucket/splits/weather_20200101_1230.grib'
        )
        # Wildcard fallback should not crash
        wildcard = file_info.formatted_output_path({'date': '*'})
        self.assertEqual(wildcard, 'gs://my_bucket/splits/weather_{date:%Y%m%d_%H%M}.grib')

    def test_formatted_output_path_datetime_format_spec_netcdf_iso(self):
        file_info = get_output_file_info(
            filename='gs://my_bucket/data/era5.nc',
            out_pattern='gs://my_bucket/splits/weather_{time:%Y%m%d_%H%M}_{variable}.nc',
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertEqual(file_info.split_dims(), ['time', 'variable'])
        self.assertEqual(
            file_info.formatted_output_path({'time': '2015-01-15T06:00', 'variable': 'z'}),
            'gs://my_bucket/splits/weather_20150115_0600_z.nc'
        )

    def test_formatted_output_path_datetime_strptime_nested_braces(self):
        # Single field from review comment
        file_info = get_output_file_info(
            filename='gs://test-input/test-file.grib',
            out_pattern='{datetime.strptime(f"{time}", "%H%M").strftime("%H:%M:%S")}.grib',
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertEqual(file_info.split_dims(), ['time'])
        self.assertEqual(file_info.formatted_output_path({'time': '1200'}), '12:00:00.grib')
        self.assertEqual(file_info.formatted_output_path({'time': '0000'}), '00:00:00.grib')

        # Full example from issue #535
        file_info = get_output_file_info(
            filename='gs://test-input/test-file.grib',
            out_pattern=(
                'gs://test-output/splits/'
                'test-file_{date}-{datetime.strptime(f"{time}", "%H%M").strftime("%H:%M:%S")}.grib'
            ),
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertEqual(file_info.split_dims(), ['date', 'time'])
        self.assertEqual(
            file_info.formatted_output_path({'date': '20200101', 'time': '1200'}),
            'gs://test-output/splits/test-file_20200101-12:00:00.grib'
        )

    def test_formatted_output_path_datetime_expr_quotes(self):
        splits = {'time': '0600'}
        # Single quotes inside expression
        file_info = get_output_file_info(
            filename='gs://test-input/test-file.grib',
            out_pattern="{datetime.strptime(f'{time}', '%H%M').strftime('%H:%M:%S')}.grib",
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertEqual(file_info.formatted_output_path(splits), '06:00:00.grib')

        # Double quotes inside expression
        file_info = get_output_file_info(
            filename='gs://test-input/test-file.grib',
            out_pattern='{datetime.strptime(f"{time}", "%H%M").strftime("%H:%M:%S")}.grib',
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertEqual(file_info.formatted_output_path(splits), '06:00:00.grib')

        # Mixed quotes inside expression
        file_info = get_output_file_info(
            filename='gs://test-input/test-file.grib',
            out_pattern='{datetime.strptime(f"{time}", \'%H%M\').strftime("%H:%M:%S")}.grib',
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertEqual(file_info.formatted_output_path(splits), '06:00:00.grib')

        # Outer quotes preserved with datetime format spec
        file_info = get_output_file_info(
            filename='gs://test-input/test-file.grib',
            out_pattern="'weather_{date:%Y%m%d_%H%M}.grib'",
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertEqual(
            file_info.formatted_output_path({'date': '20200101'}),
            "'weather_20200101_0000.grib'"
        )
        file_info = get_output_file_info(
            filename='gs://test-input/test-file.grib',
            out_pattern='"weather_{date:%Y%m%d_%H%M}.grib"',
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertEqual(
            file_info.formatted_output_path({'date': '20200101'}),
            '"weather_20200101_0000.grib"'
        )

    def test_formatted_output_path_positional_format_spec_and_escaped_braces(self):
        file_info = get_output_file_info(
            filename='gs://my_bucket/data_to_split/2020/01/21.grib',
            out_pattern='gs://my_bucket/splits/{{lit}}_{2}-{1}-{0}_{date:%Y%m%d}_{level:04d}.grib',
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertEqual(file_info.split_dims(), ['date', 'level'])
        self.assertEqual(
            file_info.formatted_output_path({'date': '20200121', 'level': 500}),
            'gs://my_bucket/splits/{lit}_2020-01-21_20200121_0500.grib'
        )

    def test_formatted_output_path_blocks_unsafe_expressions(self):
        file_info = get_output_file_info(
            filename='gs://my_bucket/data/file.grib',
            out_pattern='gs://my_bucket/splits/{__import__("os").system("echo bad")}_{variable}.grib',
            out_dir=None,
            input_base_dir='ignored'
        )
        actual = file_info.formatted_output_path({'variable': 't'})
        self.assertEqual(
            actual,
            'gs://my_bucket/splits/{__import__("os").system("echo bad")}_t.grib'
        )

    def test_has_dynamic_formatting(self):
        simple = get_output_file_info(
            filename='gs://my_bucket/data/2020/01/21.grib',
            out_pattern='gs://my_bucket/splits/{2}-{1}-{0}_{typeOfLevel}_{shortName}.grib',
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertFalse(simple.has_dynamic_formatting())

        fmt_spec = get_output_file_info(
            filename='gs://my_bucket/data/file.grib',
            out_pattern='gs://my_bucket/splits/weather_{date:%Y%m%d_%H%M}.grib',
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertTrue(fmt_spec.has_dynamic_formatting())

        strptime_expr = get_output_file_info(
            filename='gs://my_bucket/data/file.grib',
            out_pattern='{datetime.strptime(f"{time}", "%H%M").strftime("%H:%M:%S")}.grib',
            out_dir=None,
            input_base_dir='ignored'
        )
        self.assertTrue(strptime_expr.has_dynamic_formatting())


if __name__ == '__main__':
    unittest.main()
