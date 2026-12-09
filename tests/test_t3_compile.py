from chatterbox.models.t3.t3_cuda_graphs import TOKEN_LIMIT, get_next_bucket

from fatterbox.t3_compile import bucket_keys


def test_bucket_keys_cover_every_position():
    keys = bucket_keys()
    assert keys == sorted(set(keys))
    assert keys[-1] == TOKEN_LIMIT
    assert all(get_next_bucket(position) in keys for position in range(1, TOKEN_LIMIT + 1))


def test_bucket_keys_are_only_reachable_buckets():
    reachable = {get_next_bucket(position) for position in range(1, TOKEN_LIMIT + 1)}
    assert set(bucket_keys()) == reachable
