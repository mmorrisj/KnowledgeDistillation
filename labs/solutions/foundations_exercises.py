"""Worked answers for labs/01_foundations/00_exercises.ipynb.

Try each exercise yourself first: the check in the notebook tells you what is wrong.
"""


def count_parameters(model):
    """How many numbers the model has learned, in total."""
    return sum(p.numel() for p in model.parameters())


def weights_gb(n_parameters, bits_per_parameter):
    """Memory for the weights alone, in GB (1e9 bytes)."""
    total_bytes = n_parameters * bits_per_parameter / 8
    return total_bytes / 1e9


def api_cost_per_1k(in_tokens, out_tokens, usd_per_mtok_in, usd_per_mtok_out):
    """Dollars for 1,000 requests."""
    one_request = (in_tokens * usd_per_mtok_in + out_tokens * usd_per_mtok_out) / 1_000_000
    return one_request * 1000


def break_even_requests_per_day(api_per_1k, instance_usd_per_hour):
    """Requests per day at which the two cost the same."""
    machine_per_day = instance_usd_per_hour * 24
    api_per_request = api_per_1k / 1000
    return machine_per_day / api_per_request
