# -*- coding: utf-8 -*-
"""Lightnet must only load registered models, never caller-supplied file paths.

A Lightnet config is an executable Python file and its weights are unpickled,
so honouring a path from a web request is remote code execution.
"""
import pytest

from wbia.algo.detect import lightnet


@pytest.fixture
def no_download(monkeypatch):
    """Record downloads instead of performing them."""
    calls = []

    def fake_grab_file_url(url, **kwargs):
        calls.append((url, kwargs))
        return '/cache/' + url.rsplit('/', 1)[-1]

    monkeypatch.setattr(lightnet.ut, 'grab_file_url', fake_grab_file_url)
    return calls


def test_registered_tag_resolves_config_and_its_weights(no_download):
    config, weight = lightnet._resolve_model_filepaths('seaturtle', None)
    assert config == '/cache/detect.lightnet.sea_turtle.py'
    assert weight == '/cache/detect.lightnet.sea_turtle.weights'
    assert [url for url, _ in no_download] == [
        lightnet.CONFIG_URL_DICT['seaturtle'],
        lightnet.CONFIG_URL_DICT['seaturtle'].replace('.py', '.weights'),
    ]
    assert all(kwargs.get('check_hash') is True for _, kwargs in no_download)
    assert all(kwargs.get('appname') == 'lightnet' for _, kwargs in no_download)


def test_same_tag_for_config_and_weight(no_download):
    config, weight = lightnet._resolve_model_filepaths('lynx', 'lynx')
    assert config == '/cache/detect.lightnet.lynx.py'
    assert weight == '/cache/detect.lightnet.lynx.weights'


def test_default_model_when_nothing_given(no_download):
    config, weight = lightnet._resolve_model_filepaths(None, None)
    assert config == '/cache/detect.lightnet.candidacy.py'
    assert weight == '/cache/detect.lightnet.candidacy.weights'


def test_default_config_with_a_weight_tag(no_download):
    config, weight = lightnet._resolve_model_filepaths(None, 'lynx')
    assert config == '/cache/detect.lightnet.candidacy.py'
    assert weight == '/cache/detect.lightnet.lynx.weights'


def test_weight_tag_may_differ_from_config_tag(no_download):
    config, weight = lightnet._resolve_model_filepaths('lynx', 'seaturtle')
    assert config == '/cache/detect.lightnet.lynx.py'
    assert weight == '/cache/detect.lightnet.sea_turtle.weights'


@pytest.mark.parametrize(
    'config_filepath, weight_filepath',
    [
        ('/data/db/_ibsdb/uploads/some_upload/payload.py', None),
        ('/data/db/_ibsdb/uploads/some_upload/payload.py', '/etc/hostname'),
        ('seaturtle', '/etc/hostname'),
        ('seaturtle', '/data/db/_ibsdb/uploads/upload.png'),
        (None, '/etc/hostname'),
        ('../../uploads/payload.py', None),
        ('https://example.com/payload.py', None),
        ('seaturtle ', None),
        ('', None),
        ('training_kit', None),
        ('seaturtle', 'training_kit'),
        (['seaturtle'], None),
        ('seaturtle', 5),
        ('seaturtle', {'path': '/etc/hostname'}),
        (True, None),
    ],
)
def test_anything_but_a_registered_tag_is_rejected(
    no_download, config_filepath, weight_filepath
):
    with pytest.raises(ValueError):
        lightnet._resolve_model_filepaths(config_filepath, weight_filepath)
    assert no_download == []


def test_str_subclass_holding_a_registered_tag_is_rejected(no_download):
    class Sneaky(str):
        pass

    with pytest.raises(ValueError):
        lightnet._resolve_model_filepaths(Sneaky('seaturtle'), None)
    with pytest.raises(ValueError):
        lightnet._resolve_model_filepaths('seaturtle', Sneaky('seaturtle'))
    assert no_download == []


def test_existing_file_on_disk_is_still_rejected(no_download, tmp_path):
    payload = tmp_path / 'payload.py'
    payload.write_text('raise SystemExit("config file was executed")\n')
    weights = tmp_path / 'payload.weights'
    weights.write_bytes(b'not weights')
    with pytest.raises(ValueError):
        lightnet._resolve_model_filepaths(str(payload), str(weights))
    with pytest.raises(ValueError):
        lightnet._resolve_model_filepaths('seaturtle', str(weights))
    assert no_download == []


def test_detect_rejects_a_path_before_loading_anything(
    no_download, tmp_path, monkeypatch
):
    payload = tmp_path / 'payload.py'
    payload.write_text('raise SystemExit("config file was executed")\n')

    def fail(*args, **kwargs):
        raise AssertionError('the network must not be created for a rejected model')

    monkeypatch.setattr(lightnet, '_create_network', fail)
    with pytest.raises(ValueError):
        lightnet.detect(
            [], [], config_filepath=str(payload), weight_filepath='/etc/hostname'
        )
    assert no_download == []


def test_every_registered_model_tag_resolves(no_download):
    for tag in lightnet.CONFIG_URL_DICT:
        if tag in lightnet._NON_MODEL_TAGS:
            continue
        config, weight = lightnet._resolve_model_filepaths(tag, None)
        assert config.endswith('.py') and weight.endswith('.weights')
