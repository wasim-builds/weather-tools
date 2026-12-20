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

import ast
from dataclasses import dataclass
import datetime
import logging
import os
import typing as t

logger = logging.getLogger(__name__)

GRIB_FILE_ENDINGS = ('.grib', '.grb', '.grb2', '.grib2', '.gb')
NETCDF_FILE_ENDINGS = ('.nc', '.cd')

_NON_DIM_NAMES = frozenset({'datetime', 'str', 'int', 'float'})
_DATETIME_NAMESPACE = object()
_ALLOWED_BUILTINS: t.Dict[str, t.Callable[..., t.Any]] = {
    'str': str,
    'int': int,
    'float': float,
}
_DATETIME_NAMESPACE_ATTRS: t.Dict[str, t.Any] = {
    'datetime': datetime.datetime,
    'date': datetime.date,
    'time': datetime.time,
    'timedelta': datetime.timedelta,
    'strptime': datetime.datetime.strptime,
    'fromisoformat': datetime.datetime.fromisoformat,
    'fromtimestamp': datetime.datetime.fromtimestamp,
}
_ALLOWED_DATETIME_CLASS_METHODS = frozenset({'strptime', 'fromisoformat', 'fromtimestamp'})
_ALLOWED_DATETIME_INSTANCE_ATTRS = frozenset({
    'year', 'month', 'day', 'hour', 'minute', 'second', 'microsecond',
    'strftime', 'replace', 'isoformat', 'date', 'time',
})
_ALLOWED_STR_METHODS = frozenset({
    'zfill', 'strip', 'lstrip', 'rstrip', 'lower', 'upper',
    'replace', 'split', 'startswith', 'endswith',
})
_DATETIME_STRPTIME_FORMATS = (
    ('%Y%m%d%H%M%S', 14),
    ('%Y%m%d%H%M', 12),
    ('%Y%m%d_%H%M%S', 15),
    ('%Y%m%d_%H%M', 13),
    ('%Y%m%d%H', 10),
    ('%Y%m%d', 8),
    ('%H%M%S', 6),
    ('%H%M', 4),
)


def _iter_template_parts(template: str) -> t.List[t.Tuple[str, t.Optional[str]]]:
    """Parse a template into ``(literal, field_content)`` pairs.

    Handles escaped ``{{`` / ``}}`` outside fields, nested braces inside
    fields (such as f-strings ``f"{time}"``), and quoted strings containing
    braces. Unmatched ``{`` characters are preserved as literal text.
    """
    parts: t.List[t.Tuple[str, t.Optional[str]]] = []
    literal: t.List[str] = []
    i = 0
    n = len(template)

    while i < n:
        ch = template[i]
        if ch == '{':
            if i + 1 < n and template[i + 1] == '{':
                literal.append('{')
                i += 2
                continue
            # Scan balanced braces, respecting quoted strings.
            start = i + 1
            j = start
            depth = 1
            quote: t.Optional[str] = None
            while j < n and depth > 0:
                c = template[j]
                if quote is not None:
                    if c == '\\' and j + 1 < n:
                        j += 2
                        continue
                    if c == quote:
                        quote = None
                else:
                    if c in ("'", '"'):
                        quote = c
                    elif c == '{':
                        depth += 1
                    elif c == '}':
                        depth -= 1
                j += 1
            if depth == 0:
                parts.append((''.join(literal), template[start:j - 1]))
                literal = []
                i = j
            else:
                literal.append(ch)
                i += 1
        elif ch == '}' and i + 1 < n and template[i + 1] == '}':
            literal.append('}')
            i += 2
        else:
            literal.append(ch)
            i += 1

    if literal or not parts:
        parts.append((''.join(literal), None))
    return parts


def _split_field_spec(field: str) -> t.Tuple[str, t.Optional[str], t.Optional[str]]:
    """Split a template field into ``(expr, conversion, format_spec)``.

    Only recognizes ``!`` and ``:`` at parenthesis/bracket/brace depth 0 and
    outside quoted string literals so colons inside ``strftime("%H:%M:%S")``
    are kept as part of the expression.
    """
    depth = 0
    quote: t.Optional[str] = None
    i = 0
    n = len(field)

    while i < n:
        c = field[i]
        if quote is not None:
            if c == '\\' and i + 1 < n:
                i += 2
                continue
            if c == quote:
                quote = None
        else:
            if c in ("'", '"'):
                quote = c
            elif c in ('(', '[', '{'):
                depth += 1
            elif c in (')', ']', '}') and depth > 0:
                depth -= 1
            elif depth == 0:
                if c == '!' and i + 1 < n and field[i + 1] in ('s', 'r', 'a'):
                    if i + 2 == n or field[i + 2] == ':':
                        expr = field[:i].strip()
                        conversion = field[i + 1]
                        fmt_spec = field[i + 3:] if i + 2 < n else None
                        return expr, conversion, fmt_spec
                elif c == ':':
                    return field[:i].strip(), None, field[i + 1:]
        i += 1

    return field.strip(), None, None


def _parse_datetime_value(
    value: t.Any,
) -> t.Optional[t.Union[datetime.datetime, datetime.date, datetime.time]]:
    """Convert a string/int date or time value into a datetime object if possible."""
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value
    text = str(value).strip()
    if not text:
        return None
    iso_text = text[:-1] + '+00:00' if text.endswith('Z') else text
    try:
        return datetime.datetime.fromisoformat(iso_text)
    except ValueError:
        pass
    for fmt, expected_len in _DATETIME_STRPTIME_FORMATS:
        if len(text) != expected_len:
            continue
        try:
            return datetime.datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _apply_format(
    value: t.Any,
    conversion: t.Optional[str],
    format_spec: t.Optional[str],
    raw_field: str,
) -> str:
    """Apply optional conversion and format specifier to a field value."""
    if conversion == 's':
        value = str(value)
    elif conversion == 'r':
        value = repr(value)
    elif conversion == 'a':
        value = ascii(value)

    if not format_spec:
        return str(value)

    if '%' in format_spec and not isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        parsed = _parse_datetime_value(value)
        if parsed is None:
            return '{' + raw_field + '}'
        return parsed.strftime(format_spec)

    try:
        return format(value, format_spec)
    except (ValueError, TypeError):
        return '{' + raw_field + '}'


def _resolve_attribute(obj: t.Any, attr: str) -> t.Any:
    """Resolve an attribute against a strict allowlist."""
    if attr.startswith('_'):
        raise ValueError(f'Disallowed attribute access: {attr!r}')
    if obj is _DATETIME_NAMESPACE:
        if attr in _DATETIME_NAMESPACE_ATTRS:
            return _DATETIME_NAMESPACE_ATTRS[attr]
        raise ValueError(f'Disallowed datetime attribute: {attr!r}')
    if obj in (datetime.datetime, datetime.date, datetime.time):
        if attr in _ALLOWED_DATETIME_CLASS_METHODS:
            return getattr(obj, attr)
        raise ValueError(f'Disallowed datetime class method: {attr!r}')
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        if attr in _ALLOWED_DATETIME_INSTANCE_ATTRS:
            return getattr(obj, attr)
        raise ValueError(f'Disallowed datetime attribute: {attr!r}')
    if isinstance(obj, str):
        if attr in _ALLOWED_STR_METHODS:
            return getattr(obj, attr)
        raise ValueError(f'Disallowed str method: {attr!r}')
    raise ValueError(f'Disallowed attribute access on {type(obj).__name__}: {attr!r}')


def _is_allowed_callable(func: t.Any) -> bool:
    """Return True if ``func`` is explicitly permitted for template evaluation."""
    if func in _ALLOWED_BUILTINS.values():
        return True
    if func in (datetime.datetime, datetime.date, datetime.time, datetime.timedelta):
        return True
    bound_self = getattr(func, '__self__', None)
    func_name = getattr(func, '__name__', '')
    if bound_self in (datetime.datetime, datetime.date, datetime.time):
        return func_name in _ALLOWED_DATETIME_CLASS_METHODS
    if isinstance(bound_self, (datetime.datetime, datetime.date, datetime.time)):
        return func_name in _ALLOWED_DATETIME_INSTANCE_ATTRS
    if isinstance(bound_self, str):
        return func_name in _ALLOWED_STR_METHODS
    return False


def _eval_ast_node(node: ast.AST, variables: t.Dict[str, t.Any]) -> t.Any:
    """Safely evaluate a restricted Python AST node without calling ``eval``."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, variables)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id == 'datetime':
            return _DATETIME_NAMESPACE
        if node.id in _ALLOWED_BUILTINS:
            return _ALLOWED_BUILTINS[node.id]
        if node.id in variables:
            return variables[node.id]
        raise KeyError(node.id)
    if isinstance(node, ast.JoinedStr):
        return ''.join(str(_eval_ast_node(v, variables)) for v in node.values)
    if isinstance(node, ast.FormattedValue):
        val = _eval_ast_node(node.value, variables)
        conv_map = {115: 's', 114: 'r', 97: 'a'}
        conversion = conv_map.get(node.conversion)
        fmt_spec = _eval_ast_node(node.format_spec, variables) if node.format_spec is not None else None
        return _apply_format(val, conversion, fmt_spec, '')
    if isinstance(node, ast.Attribute):
        return _resolve_attribute(_eval_ast_node(node.value, variables), node.attr)
    if isinstance(node, ast.Call):
        func = _eval_ast_node(node.func, variables)
        if not _is_allowed_callable(func):
            raise ValueError(f'Disallowed callable: {func!r}')
        args = [_eval_ast_node(arg, variables) for arg in node.args]
        kwargs: t.Dict[str, t.Any] = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise ValueError('Keyword unpacking is not allowed in templates.')
            kwargs[kw.arg] = _eval_ast_node(kw.value, variables)
        return func(*args, **kwargs)
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, variables)
        right = _eval_ast_node(node.right, variables)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        raise ValueError(f'Disallowed binary operator: {type(node.op).__name__}')
    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, variables)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f'Disallowed unary operator: {type(node.op).__name__}')
    raise ValueError(f'Disallowed syntax in template expression: {type(node).__name__}')


@dataclass
class OutFileInfo:
    """Holds data required to construct an output file name.

    Attributes:
        file_name_template: base output path, may contain python-style formatting
                            marks. This can be a base directory or a full name.
        formatting: added after file_name_template to add formatting. Only used
                    when using --output-dir.
        ending: file ending.
        template_folders: list of input file directory structure. Only used with
                          --output-template
    """
    file_name_template: str
    formatting: str
    ending: str
    template_folders: t.List[str]

    def __repr__(self):
        return self.unformatted_output_path()

    def unformatted_output_path(self):
        """Construct output file name with formatting marks."""
        return self.file_name_template + self.formatting + self.ending

    def has_dynamic_formatting(self) -> bool:
        """Return True if the template contains format specs or expressions
        beyond simple ``{dim}`` / ``{0}`` placeholders."""
        for _, field in _iter_template_parts(self.unformatted_output_path()):
            if field is None or not field:
                continue
            expr, conversion, format_spec = _split_field_spec(field)
            if conversion is not None or format_spec is not None:
                return True
            if not expr.isdigit() and not expr.isidentifier():
                return True
        return False

    def split_dims(self) -> t.List[str]:
        keys: t.List[str] = []
        for _, field in _iter_template_parts(self.unformatted_output_path()):
            if field is None or not field:
                continue
            expr, _, _ = _split_field_spec(field)
            if not expr or expr.isdigit():
                continue
            try:
                tree = ast.parse(expr, mode='eval')
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name) and node.id not in _NON_DIM_NAMES:
                        keys.append(str(node.id))
            except SyntaxError:
                keys.append(expr)
        return list(dict.fromkeys(keys))

    def _eval_field(self, field: str, variables: t.Dict[str, t.Any]) -> str:
        """Evaluate a single template field safely with optional format spec.

        Supports simple variable references, format specifiers like
        ``{date:%Y%m%d_%H%M}``, and datetime expressions like
        ``{datetime.strptime(f"{time}", "%H%M").strftime("%H:%M:%S")}`` or
        ``{datetime.datetime.strptime(time, "%Y-%m").strftime("%Y")}``.
        """
        expr, conversion, format_spec = _split_field_spec(field)
        try:
            tree = ast.parse(expr, mode='eval')
            value = _eval_ast_node(tree, variables)
        except Exception:
            return '{' + field + '}'
        return _apply_format(value, conversion, format_spec, field)

    def formatted_output_path(self, splits: t.Dict[str, t.Any]) -> str:
        """Construct output file name with formatting applied.

        Handles:
        - Simple variable substitution: ``{variable}``
        - Positional template folders: ``{0}``, ``{}``
        - Datetime format specifiers: ``{date:%Y%m%d_%H%M}``
        - Datetime expressions: ``{datetime.strptime(f"{time}", "%H%M").strftime("%H:%M:%S")}``
        - Mixed templates with quotes, nested braces, and escaped ``{{``/``}}``
        """
        template = self.unformatted_output_path()

        variables: t.Dict[str, t.Any] = dict(splits)
        for i, folder in enumerate(self.template_folders):
            variables[str(i)] = folder
            variables[f'_{i}'] = folder

        result: t.List[str] = []
        for literal, field in _iter_template_parts(template):
            result.append(literal)
            if field is None:
                continue
            if not field:
                result.append('{}')
                continue
            expr, conversion, format_spec = _split_field_spec(field)
            if expr.isdigit() and int(expr) < len(self.template_folders):
                result.append(_apply_format(
                    self.template_folders[int(expr)], conversion, format_spec, field
                ))
            else:
                result.append(self._eval_field(field, variables))

        return ''.join(result)


def get_output_file_info(filename: str,
                         input_base_dir: str = '',
                         out_pattern: t.Optional[str] = None,
                         out_dir: t.Optional[str] = None,
                         formatting: str = '') -> OutFileInfo:
    """Construct the base output file name by applying the out_pattern to the
    filename.

    Example:
        filename = 'gs://my_bucket/data_to_split/2020/01/21.nc'
        out_pattern = 'gs://my_bucket/splits/{2}-{1}-{0}_old_data.'
        resulting output base = 'gs://my_bucket/splits/2020-01-21_old_data.'
        resulting file ending = '.nc'

    Args:
        filename: input file to be split
        out_pattern: pattern to apply when creating output file
        out_dir: directory to replace input base directory
        formatting: output formatting of split fields. Required when using
            out_dir, ignored when using out_pattern.
        input_base_dir: used if out_pattern does not contain any '{}'
            substitutions.
            The output file is then created by replacing this part of the input
            name with the output pattern.
    """
    split_name, ending = os.path.splitext(filename)
    if ending in GRIB_FILE_ENDINGS or ending in NETCDF_FILE_ENDINGS:
        filename = split_name
    else:
        ending = ''

    if out_dir and not formatting:
        raise ValueError('No formatting specified when using --output-dir.')
    if out_dir:
        return OutFileInfo(
            f'{filename.replace(input_base_dir, out_dir)}',
            formatting,
            ending,
            []
        )

    if out_pattern:
        in_sections = []
        path = filename
        while path:
            prev_path = path
            path, tail = os.path.split(path)
            if path == prev_path:
                break
            in_sections.append(tail)
        # setting formatting and ending to empty strings since they are
        # part of the specified pattern.
        return OutFileInfo(out_pattern, '', '', in_sections)

    raise ValueError('no output specified.')
