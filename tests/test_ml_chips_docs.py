"""
Keep the format specifications in docs/formats/ in step with the code
(rsgispy.ml.chips._schema): the generated files must match, the field and
column tables must list exactly the fields and columns the code defines, and
the example must be valid.
"""

import json
import os
import re

import pytest

from rsgispy.ml import chips
from rsgispy.ml.chips import _schema
from rsgispy.ml.chips.packs import PACK_CHECKS
from rsgispy.ml.chips.spec import DatasetSpec
from rsgispy.ml.chips.validate import CHECKS

from chips_scene import DOCS_FORMATS, EXAMPLE_DATASET_JSON

CHIP_DATASET_RST = os.path.join(DOCS_FORMATS, "chip_dataset.rst")
TRAINING_PACK_RST = os.path.join(DOCS_FORMATS, "training_pack.rst")


def _read(path):
    with open(path, encoding="utf-8") as fp:
        return fp.read()


def _rst_tables(rst_text, prefix):
    """``{name: [first-column names]}`` of the list-tables named ``prefix-*``."""
    tables = {}
    for block in rst_text.split(".. list-table::")[1:]:
        match = re.search(r"^\s+:name: " + re.escape(prefix) + r"-([a-z0-9-]+)\s*$", block, re.M)
        if not match:
            continue
        body = block.split("\n\n", 1)[1] if "\n\n" in block else ""
        rows = []
        for line in body.splitlines():
            if line and not line.startswith(" "):
                break
            row = re.match(r"^   \* - ``([^`]+)``\s*$", line)
            if row:
                rows.append(row.group(1))
        tables[match.group(1).replace("-", "_")] = rows
    return tables


def test_generated_format_files_are_up_to_date(tmp_path):
    paths = chips.write_format_files(str(tmp_path))
    assert paths
    for path in paths:
        rel = os.path.relpath(path, str(tmp_path))
        committed = os.path.join(DOCS_FORMATS, rel)
        assert os.path.isfile(committed), f"{rel} is missing from docs/formats"
        assert _read(committed) == _read(path), (
            f"docs/formats/{rel} is out of date: run "
            "python -c \"from rsgispy.ml.chips import write_format_files; "
            "write_format_files('docs/formats')\""
        )


def test_example_is_valid():
    with open(EXAMPLE_DATASET_JSON, encoding="utf-8") as fp:
        data = json.load(fp)
    DatasetSpec.from_dict(data)
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator(chips.dataset_json_schema()).validate(data)


def test_field_tables_list_the_spec_fields():
    tables = _rst_tables(_read(CHIP_DATASET_RST), "chip-dataset-fields")
    assert set(tables) == set(_schema.SPEC_FIELD_TABLES)
    for name, fields in _schema.SPEC_FIELD_TABLES.items():
        assert tables[name] == [f.name for f in fields], f"fields of '{name}'"


def test_column_tables_list_the_index_columns():
    tables = _rst_tables(_read(CHIP_DATASET_RST), "chip-dataset-columns")
    assert set(tables) == set(_schema.GPKG_COLUMN_TABLES)
    for name, columns in _schema.GPKG_COLUMN_TABLES.items():
        assert tables[name] == [c.name for c in columns], f"columns of '{name}'"


def test_stats_tables_list_the_stats_fields():
    tables = _rst_tables(_read(CHIP_DATASET_RST), "chip-stats-fields")
    assert set(tables) == set(_schema.NORM_STATS_FIELD_TABLES)
    for name, fields in _schema.NORM_STATS_FIELD_TABLES.items():
        assert tables[name] == [f.name for f in fields], f"fields of '{name}'"


def test_checks_table_lists_the_checks():
    tables = _rst_tables(_read(CHIP_DATASET_RST), "chip-dataset")
    assert tables["checks"] == list(CHECKS)


def test_spec_page_version_matches_the_code():
    text = _read(CHIP_DATASET_RST)
    assert f":Format version: {_schema.SCHEMA_VERSION}" in text
    assert f".. |chips_schema_version| replace:: {_schema.SCHEMA_VERSION}" in text


def test_training_pack_tables_list_the_pack_fields():
    text = _read(TRAINING_PACK_RST)
    for prefix, defined in (("training-pack-fields", _schema.PACK_MANIFEST_FIELD_TABLES),
                            ("training-pack-sample-fields", _schema.PACK_SAMPLE_FIELD_TABLES)):
        tables = _rst_tables(text, prefix)
        assert set(tables) == set(defined), prefix
        for name, fields in defined.items():
            assert tables[name] == [f.name for f in fields], f"fields of '{name}'"


def test_training_pack_checks_table_lists_the_checks():
    tables = _rst_tables(_read(TRAINING_PACK_RST), "training-pack")
    assert tables["checks"] == list(PACK_CHECKS)


def test_training_pack_page_version_matches_the_code():
    text = _read(TRAINING_PACK_RST)
    assert f":Format version: {_schema.PACK_VERSION}" in text
    assert f".. |pack_version| replace:: {_schema.PACK_VERSION}" in text
