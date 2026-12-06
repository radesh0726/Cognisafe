import socket

import pytest

from app.ssrf import check_url_safe_to_fetch


def fake_getaddrinfo(ips):
    def _fake(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ips]
    return _fake


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost/",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata address
        "http://[::1]/",
        "http://0.0.0.0/",
        "http://172.16.0.1/",
        "http://100.64.0.1/",
        "http://2130706433/",                         # decimal form of 127.0.0.1
        "http://[::ffff:127.0.0.1]/",                 # IPv6-wrapped loopback
        "ftp://8.8.8.8/",
        "http://user:pw@8.8.8.8/",
        "http://8.8.8.8:22/",
    ],
)
def test_unsafe_urls_are_blocked(url):
    ok, reason = check_url_safe_to_fetch(url)
    assert ok is False
    assert reason


def test_public_ip_literal_is_allowed():
    ok, _ = check_url_safe_to_fetch("https://8.8.8.8/")
    assert ok is True


def test_hostname_resolving_to_private_ip_is_blocked(monkeypatch):
    monkeypatch.setattr("app.ssrf.socket.getaddrinfo", fake_getaddrinfo(["10.0.0.7"]))
    ok, _ = check_url_safe_to_fetch("https://innocent-looking.example.com/")
    assert ok is False


def test_mixed_public_and_private_results_are_blocked(monkeypatch):
    monkeypatch.setattr("app.ssrf.socket.getaddrinfo", fake_getaddrinfo(["8.8.8.8", "127.0.0.1"]))
    ok, _ = check_url_safe_to_fetch("https://example.com/")
    assert ok is False


def test_public_hostname_is_allowed(monkeypatch):
    monkeypatch.setattr("app.ssrf.socket.getaddrinfo", fake_getaddrinfo(["8.8.8.8"]))
    ok, _ = check_url_safe_to_fetch("https://example.com/")
    assert ok is True


def test_unresolvable_host_is_blocked(monkeypatch):
    def boom(*args, **kwargs):
        raise socket.gaierror("no such host")
    monkeypatch.setattr("app.ssrf.socket.getaddrinfo", boom)
    ok, _ = check_url_safe_to_fetch("https://does-not-exist.example.com/")
    assert ok is False