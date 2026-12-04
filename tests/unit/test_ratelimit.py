from app import ratelimit
from app.ratelimit import RateLimiter


def test_limit_is_per_client_and_frees_up_after_a_minute():
    now = [0.0]
    limiter = RateLimiter(2, clock=lambda: now[0])
    assert [limiter.wait_time("a") for _ in range(2)] == [0, 0]
    now[0] = 20
    assert limiter.wait_time("a") == 40          # the first slot frees at t=60
    assert limiter.wait_time("b") == 0
    now[0] = 60
    assert limiter.wait_time("a") == 0


def test_zero_turns_the_limit_off():
    limiter = RateLimiter(0)
    assert all(limiter.wait_time("a") == 0 for _ in range(100))


def test_idle_clients_are_forgotten(monkeypatch):
    monkeypatch.setattr(ratelimit, "MAX_CLIENTS", 3)
    now = [0.0]
    limiter = RateLimiter(5, clock=lambda: now[0])
    for c in "abcd":
        limiter.wait_time(c)
    now[0] = 100
    limiter.wait_time("new")
    assert set(limiter.hits) == {"new"}
