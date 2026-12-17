"""Module 1 exercises: how big a model is, and when running your own is cheaper."""

from __future__ import annotations

from kd_course.exercises._core import Exercise, register


def _models() -> list[tuple]:
    import torch

    small = torch.nn.Linear(4, 3)  # 12 weights + 3 biases
    stack = torch.nn.Sequential(
        torch.nn.Embedding(10, 8), torch.nn.Linear(8, 8), torch.nn.Linear(8, 2, bias=False)
    )
    partly_frozen = torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.Linear(5, 4))
    for parameter in partly_frozen[0].parameters():
        parameter.requires_grad = False
    return [(small,), (stack,), (partly_frozen,)]


register(
    Exercise(
        name="count_parameters",
        cases=_models,
        reference=lambda model: sum(p.numel() for p in model.parameters()),
        success="Every number in every weight and bias is one parameter.",
        fallback="Add up `p.numel()` for every `p` in `model.parameters()`.",
        mistakes={
            "You counted the tensors, not the numbers in them. Each tensor holds "
            "`p.numel()` parameters.": lambda model: len(list(model.parameters())),
            "You left out the frozen parameters. A frozen parameter still takes memory, so "
            "count every one.": lambda model: sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "You left out the biases. Count every tensor in `model.parameters()`, whatever "
            "its shape.": lambda model: sum(p.numel() for p in model.parameters() if p.dim() > 1),
            "You added up first dimensions only. `p.numel()` gives the count for the whole "
            "tensor.": lambda model: sum(p.shape[0] for p in model.parameters()),
        },
    )
)

register(
    Exercise(
        name="weights_gb",
        cases=lambda: [(7_600_000_000, 16), (500_000_000, 32), (1_500_000_000, 4), (1000, 8)],
        reference=lambda n_parameters, bits: n_parameters * bits / 8 / 1e9,
        success="Halving the bits per parameter halves the memory the weights need.",
        fallback="Parameters times bits gives bits; divide by 8 for bytes, then by 1e9 for GB.",
        mistakes={
            "You treated bits as bytes. There are 8 bits in a byte: divide by 8.": (
                lambda n, bits: n * bits / 1e9
            ),
            "You used 1024 cubed. This course counts a GB as 1e9 bytes, as GPU and disk sizes "
            "are usually quoted.": lambda n, bits: n * bits / 8 / 1024**3,
            "That is megabytes. Divide by 1e9 for GB.": lambda n, bits: n * bits / 8 / 1e6,
            "The bits per parameter have no effect. A 4-bit model is a quarter the size of a "
            "16-bit one.": lambda n, bits: n * 16 / 8 / 1e9,
            "You divided by the bits. More bits per parameter means more memory: "
            "multiply.": lambda n, bits: n / bits / 8 / 1e9,
        },
    )
)


def _api_cost(in_tokens, out_tokens, usd_per_mtok_in, usd_per_mtok_out):
    return (in_tokens * usd_per_mtok_in + out_tokens * usd_per_mtok_out) / 1_000_000 * 1000


register(
    Exercise(
        name="api_cost_per_1k",
        cases=lambda: [(900, 10, 3.0, 15.0), (250, 400, 0.5, 1.5), (1200, 0, 2.0, 8.0)],
        reference=_api_cost,
        success="Input tokens usually dominate a classification request: the prompt is long "
        "and the answer short.",
        fallback="One request costs (input tokens * input price + output tokens * output "
        "price) / 1,000,000. Multiply by 1,000 requests.",
        mistakes={
            "That is the cost of one request. Multiply by 1,000.": lambda i, o, pi, po: (
                (i * pi + o * po) / 1_000_000
            ),
            "Prices are per million tokens. Divide by 1,000,000.": lambda i, o, pi, po: (
                (i * pi + o * po) * 1000
            ),
            "You charged output tokens at the input price. Output tokens have their own, "
            "usually higher, price.": lambda i, o, pi, po: (i + o) * pi / 1_000_000 * 1000,
            "You left out the output tokens.": lambda i, o, pi, po: i * pi / 1_000_000 * 1000,
            "The two prices are swapped: input tokens at the input price, output tokens at "
            "the output price.": lambda i, o, pi, po: (i * po + o * pi) / 1_000_000 * 1000,
        },
    )
)

register(
    Exercise(
        name="break_even_requests_per_day",
        cases=lambda: [(2.85, 1.624), (0.4, 1.624), (12.0, 0.5)],
        reference=lambda api_per_1k, usd_per_hour: usd_per_hour * 24 / (api_per_1k / 1000),
        success="Below this volume the API is cheaper; above it, your own machine is.",
        fallback="A machine left on costs its hourly price times 24 a day. Divide that by "
        "the API's cost for one request.",
        mistakes={
            "You compared one hour of the machine with the API. The machine runs all day: "
            "multiply its hourly price by 24.": lambda api, hour: hour / (api / 1000),
            "You divided by the cost of 1,000 requests. Divide by the cost of one request, "
            "which is a thousandth of that.": lambda api, hour: hour * 24 / api,
            "The division is upside down. Daily machine cost divided by cost per "
            "request.": lambda api, hour: (api / 1000) / (hour * 24),
            "Do not round: return the exact figure.": lambda api, hour: round(
                hour * 24 / (api / 1000)
            ),
        },
    )
)
