from lane_follower.skip_trial import TRIAL_ORDER, parse_skip_request


def test_current_aliases():
    assert parse_skip_request('') == 'current'
    assert parse_skip_request('  ') == 'current'
    assert parse_skip_request('current') == 'current'
    assert parse_skip_request(None) == 'current'


def test_named_trials():
    for name in TRIAL_ORDER:
        assert parse_skip_request(name) == name
        assert parse_skip_request(f' {name} ') == name


def test_unknown_name():
    assert parse_skip_request('traffic') is None
    assert parse_skip_request('park') is None
    assert parse_skip_request('skip') is None
