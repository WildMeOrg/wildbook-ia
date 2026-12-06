# -*- coding: utf-8 -*-
"""Request parameters must not be able to place or select arbitrary files.

These tests need no database: they inspect the registered Flask rules and call
the detection wrappers with a stand-in controller.
"""
import pytest

from wbia.control import controller_inject
from wbia.web import apis, apis_detect, routes


def _registered_rules():
    app = controller_inject.get_flask_app()
    return sorted(rule.rule for rule in app.url_map.iter_rules())


def test_zip_upload_endpoint_and_page_are_gone():
    rules = _registered_rules()
    # sanity: the rule table is populated, so the assertions below mean something
    assert '/api/upload/image/' in rules
    assert '/upload/' in rules
    assert '/api/upload/zip/' not in rules
    assert '/upload/zip/' not in rules
    assert [rule for rule in rules if 'upload' in rule and 'zip' in rule] == []
    assert not hasattr(apis, 'image_upload_zip')
    assert not hasattr(routes, 'upload_zip')
    assert not hasattr(apis, 'zipfile')


class _FakeDepc(object):
    def __init__(self):
        self.configs = []

    def get_property(self, tablename, gid_list, colnames, config=None):
        self.configs.append((tablename, dict(config)))
        return [None for _ in gid_list]

    def delete_property(self, *args, **kwargs):
        raise AssertionError('not expected in these tests')


class _FakeController(object):
    def __init__(self):
        self.depc_image = _FakeDepc()


@pytest.mark.parametrize(
    'func, algo',
    [
        (apis_detect.detect_cnn_lightnet, 'lightnet'),
        (apis_detect.detect_cnn_yolo, 'yolo'),
    ],
)
def test_request_cannot_switch_the_detector(func, algo):
    ibs = _FakeController()
    func(ibs, [1], commit=False, algo='scout_detectnet_json', sensitivity=0.5)
    ((tablename, config),) = ibs.depc_image.configs
    assert tablename == 'localizations'
    assert config['algo'] == algo
    # ordinary tuning parameters are still honoured
    assert config['sensitivity'] == 0.5


def test_yolo_rejects_unregistered_models(monkeypatch):
    from wbia.algo.detect import yolo

    monkeypatch.setattr(yolo, '_registered_model_tags', lambda: {'known': 'http://x'})

    class _Detector(object):
        def __init__(self, **kwargs):
            raise AssertionError('the detector must not be built for a rejected model')

    class _PyDarknet(object):
        Darknet_YOLO_Detector = _Detector

    monkeypatch.setattr(yolo, 'pydarknet', _PyDarknet, raising=False)
    for kwargs in [
        dict(config_filepath='/etc/hostname'),
        dict(weights_filepath='/etc/hostname'),
        dict(weight_filepath='/etc/hostname'),
        dict(classes_filepath='/etc/hostname'),
        dict(class_filepath='/etc/hostname'),
        dict(config_filepath=['known']),
    ]:
        with pytest.raises(ValueError):
            yolo.detect([], **kwargs)


def test_yolo_accepts_registered_and_default_models(monkeypatch):
    from wbia.algo.detect import yolo

    monkeypatch.setattr(yolo, '_registered_model_tags', lambda: {'known': 'http://x'})
    built = []

    class _Detector(object):
        def __init__(self, **kwargs):
            built.append(kwargs)

        def detect(self, gpath_list, **kwargs):
            return iter([])

    class _PyDarknet(object):
        Darknet_YOLO_Detector = _Detector

    monkeypatch.setattr(yolo, 'pydarknet', _PyDarknet, raising=False)
    assert yolo.detect([], config_filepath='known', weights_filepath=None) == []
    assert yolo.detect([]) == []
    assert [kw['config_filepath'] for kw in built] == ['known', None]


def test_yolo_uses_the_depcache_spelling_of_weights_and_classes(monkeypatch):
    from wbia.algo.detect import yolo

    registry = {'cfg': 'http://x/cfg', 'wts': 'http://x/wts', 'cls': 'http://x/cls'}
    monkeypatch.setattr(yolo, '_registered_model_tags', lambda: registry)
    built = []
    passed_on = []

    class _Detector(object):
        def __init__(self, **kwargs):
            built.append(kwargs)

        def detect(self, gpath_list, **kwargs):
            passed_on.append(kwargs)
            return iter([])

    class _PyDarknet(object):
        Darknet_YOLO_Detector = _Detector

    monkeypatch.setattr(yolo, 'pydarknet', _PyDarknet, raising=False)
    yolo.detect([], config_filepath='cfg', weight_filepath='wts', class_filepath='cls')
    assert built[0]['config_filepath'] == 'cfg'
    assert built[0]['weights_filepath'] == 'wts'
    assert built[0]['classes_filepath'] == 'cls'
    assert 'weight_filepath' not in passed_on[0]
    assert 'class_filepath' not in passed_on[0]


def test_lightnet_model_listing_skips_non_models_and_checks_hashes():
    from wbia.algo.detect import lightnet

    seen = {}

    class _Controller(object):
        def models_cnn(self, config_dict, parse_classes, parse_line, **kwargs):
            seen['tags'] = set(config_dict)
            seen['kwargs'] = kwargs
            return {}

    apis_detect.models_cnn_lightnet(_Controller(), check_hash=False)
    assert seen['tags'] == set(lightnet.CONFIG_URL_DICT) - set(lightnet._NON_MODEL_TAGS)
    assert 'training_kit' not in seen['tags']
    assert 'seaturtle' in seen['tags']
    assert seen['kwargs'].get('check_hash') is True
