import json

import constants


def read_json(directory, name):
    path = directory / name

    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_result(name):
    return read_json(constants.RESULTS_DIR, name)


def read_summary():
    return read_json(constants.SUMMARY_DIR, "data_summary.json")
