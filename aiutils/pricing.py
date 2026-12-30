"""Model token prices and currency conversion."""

from enum import StrEnum
from typing import TypedDict

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat

from .control import check_finite_number, check_non_negative_int
from .models import AudioModels as AM
from .models import ClassificationModels as CM
from .models import ImageModels as IM
from .models import ModerationModels as MM
from .models import TextModels as TM

__PER_MILLION = 1_000_000


class Currency(StrEnum):
    USD = "USD"
    GBP = "GBP"
    EUR = "EUR"


# TODO: Update these rates when currency rates change.
# NOTE: Last updated: 10/26/2026
FX_RATES: dict[Currency, float] = {
    Currency.USD: 1.0,
    Currency.GBP: 1.33,
    Currency.EUR: 1.12,
}


class _Rates(TypedDict):
    input: float
    cached_input: float | None
    output: float


# Standard USD rates per million tokens.
# https://developers.openai.com/api/docs/pricing
_TIERED_PRICES_USD: dict[str, _Rates] = {
    TM.gpt_6_3_astra: {"input": 8, "cached_input": 0.40, "output": 40},
    TM.gpt_6_2_astra: {"input": 8, "cached_input": 0.40, "output": 40},
    TM.gpt_6_2_sol: {"input": 2, "cached_input": 0.10, "output": 10},
    TM.gpt_6_1_sol: {"input": 2, "cached_input": 0.10, "output": 10},
    TM.gpt_6_1_terra: {"input": 1, "cached_input": 0.05, "output": 5},
    TM.gpt_6_astra: {"input": 10, "cached_input": 1.00, "output": 50},
    TM.gpt_6_sol: {"input": 2, "cached_input": 0.20, "output": 10},
    TM.gpt_6_luna: {"input": 0.10, "cached_input": 0.01, "output": 0.50},
    TM.gpt_5_6_sol: {"input": 5, "cached_input": 0.50, "output": 30},
    TM.gpt_5_6_terra: {"input": 2, "cached_input": 0.20, "output": 12},
    TM.gpt_5_6_luna: {"input": 0.20, "cached_input": 0.02, "output": 1.20},
    TM.gpt_5_5: {"input": 5, "cached_input": 0.50, "output": 30},
    TM.gpt_5_5_pro: {"input": 30, "cached_input": None, "output": 180},
    TM.gpt_6_2_cyber: {"input": 40, "cached_input": 2.00, "output": 200},
    TM.gpt_6_cyber: {"input": 20, "cached_input": 2.00, "output": 100},
}

_IMAGE_MODELS = (
    IM.gpt_image_2_6_sunburst,
    IM.gpt_image_2_6_flare,
    IM.gpt_image_2_5_sunburst,
    IM.gpt_image_2_5_flare,
)

MINUTE_PRICES_USD = {
    AM.gpt_live_1_2: {"audio": 0.05, "audio_video": 0.07, "standby": 0.02},
    AM.gpt_live_1_1: {"audio": 0.05, "standby": 0.02},
    AM.gpt_realtime_translate: {"audio": 0.034},
    AM.gpt_live_transcribe: {"audio": 0.017},
    AM.gpt_realtime_whisper: {"audio": 0.017},
    AM.gpt_transcribe: {"audio": 0.0045},
}

# TODO: Update these prices when provider prices change.
_PRICES_USD: dict[str, _Rates] = {
    **_TIERED_PRICES_USD,
    TM.gpt_5_6_cyber: {"input": 12.50, "cached_input": 1.25, "output": 75},
    TM.gpt_rosalind_research: {
        "input": 5,
        "cached_input": 0.50,
        "output": 25,
    },
    TM.chat_latest: {"input": 5, "cached_input": 0.50, "output": 30},
    MM.omni_moderation_latest: {"input": 0, "cached_input": None, "output": 0},
    # Use image tokens for image models and audio tokens for audio models.
    **{
        model: {"input": 8, "cached_input": 2.00, "output": 30}
        for model in _IMAGE_MODELS
    },
    AM.gpt_realtime_2_1: {"input": 32, "cached_input": 0.40, "output": 64},
    AM.gpt_realtime_2_1_mini: {"input": 10, "cached_input": 0.3, "output": 20},
    AM.gpt_realtime_1_5: {"input": 32, "cached_input": 0.40, "output": 64},
    AM.gpt_audio_1_5: {"input": 32, "cached_input": None, "output": 64},
    TM.gpt_5_2: {"input": 1.75, "cached_input": 0.175, "output": 14.0},
    TM.gpt_5_4: {"input": 2.50, "cached_input": 0.25, "output": 15.00},
    TM.gpt_5_4_mini: {"input": 0.75, "cached_input": 0.075, "output": 4.50},
    TM.gpt_5_4_nano: {"input": 0.20, "cached_input": 0.02, "output": 1.25},
    TM.gpt_5_4_pro: {"input": 30.00, "cached_input": None, "output": 180.00},
    TM.gpt_5_2_pro: {"input": 21.00, "cached_input": None, "output": 168.00},
    TM.gpt_5_1: {"input": 1.25, "cached_input": 0.125, "output": 10.00},
    TM.gpt_5: {"input": 1.25, "cached_input": 0.125, "output": 10.00},
    TM.gpt_5_mini: {"input": 0.25, "cached_input": 0.025, "output": 2.00},
    TM.gpt_5_nano: {"input": 0.05, "cached_input": 0.005, "output": 0.40},
    TM.gpt_5_pro: {"input": 15.00, "cached_input": None, "output": 120.00},
    TM.gpt_4_1: {"input": 2.00, "cached_input": 0.50, "output": 8.00},
    TM.gpt_4_1_mini: {"input": 0.40, "cached_input": 0.10, "output": 1.60},
    TM.gpt_4_1_nano: {"input": 0.10, "cached_input": 0.025, "output": 0.40},
    TM.gpt_4o: {"input": 2.50, "cached_input": 1.25, "output": 10.00},
    TM.gpt_4o_mini: {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    TM.o4_mini: {"input": 1.10, "cached_input": 0.275, "output": 4.40},
    TM.o3: {"input": 2.00, "cached_input": 0.50, "output": 8.00},
    TM.o3_mini: {"input": 1.10, "cached_input": 0.55, "output": 4.40},
    TM.o3_pro: {"input": 20.00, "cached_input": None, "output": 80.00},
    TM.o1: {"input": 15.00, "cached_input": 7.50, "output": 60.00},
    TM.o1_mini: {"input": 1.10, "cached_input": 0.55, "output": 4.40},
    TM.o1_pro: {"input": 150.00, "cached_input": None, "output": 600.00},
    TM.gpt_4o_2024_05_13: {"input": 5.00, "cached_input": None, "output": 15.00},
    TM.gpt_4_turbo_2024_04_09: {"input": 10.00, "cached_input": None, "output": 30.00},
    TM.gpt_4_0125_preview: {"input": 10.00, "cached_input": None, "output": 30.00},
    TM.gpt_4_1106_preview: {"input": 10.00, "cached_input": None, "output": 30.00},
    TM.gpt_4_1106_vision_preview: {
        "input": 10.00,
        "cached_input": None,
        "output": 30.00,
    },
    TM.gpt_4_0613: {"input": 30.00, "cached_input": None, "output": 60.00},
    TM.gpt_4_0314: {"input": 30.00, "cached_input": None, "output": 60.00},
    TM.gpt_4_32k: {"input": 60.00, "cached_input": None, "output": 120.00},
    TM.gpt_3_5_turbo: {"input": 0.50, "cached_input": None, "output": 1.50},
    TM.gpt_3_5_turbo_0125: {"input": 0.50, "cached_input": None, "output": 1.50},
    TM.gpt_3_5_turbo_1106: {"input": 1.00, "cached_input": None, "output": 2.00},
    TM.gpt_3_5_turbo_0613: {"input": 1.50, "cached_input": None, "output": 2.00},
    TM.gpt_3_5_0301: {"input": 1.50, "cached_input": None, "output": 2.00},
    TM.gpt_3_5_turbo_instruct: {"input": 1.50, "cached_input": None, "output": 2.00},
    TM.gpt_3_5_turbo_16k_0613: {"input": 3.00, "cached_input": None, "output": 4.00},
    TM.davinci_002: {"input": 2.00, "cached_input": None, "output": 2.00},
    TM.babbage_002: {"input": 0.40, "cached_input": None, "output": 0.40},
    CM.jev_1_14_0: {"input": 0.042, "cached_input": None, "output": 0.00},
    CM.jev_1_13_0: {"input": 0.042, "cached_input": None, "output": 0.00},
    CM.jev: {"input": 0.042, "cached_input": None, "output": 0.00},
}


def _scale_up(value):
    """Scale the value to avoid floating point errors."""
    return value * __PER_MILLION


def _scale_down(value):
    """Scale the value back down after avoiding floating point errors."""
    return value / __PER_MILLION


def _calc_price(tokens, rate) -> float:
    if tokens is None or rate is None:
        return 0
    if tokens == 0 or rate == 0:
        return 0
    return tokens * rate / __PER_MILLION


class Price(BaseModel):
    """USD price per million tokens.

    Attributes:
        name: The model name.
        input: Price of prompt tokens.
        cached_input: Price of cached prompt tokens, if available.
        output: Price of completion tokens.
        discount: The discount factor applied to the total cost.
    """

    model_config = ConfigDict(allow_inf_nan=False, frozen=True)
    input: NonNegativeFloat
    output: NonNegativeFloat
    name: str = Field(..., min_length=1)
    cached_input: NonNegativeFloat | None
    discount: PositiveFloat = 1

    def convert_currency(
        self,
        *,
        currency: str,
        fx_rates: dict[str, float] | dict[Currency, float] = FX_RATES,
    ) -> "Price":
        """Convert the price to the specified currency."""
        curr = Currency(currency)
        rate = fx_rates[curr]
        check_finite_number(rate, "Exchange rate")
        if rate == 0:
            raise ZeroDivisionError(f"FX rate for {curr} cannot be zero.")

        return Price(
            name=self.name,
            input=self.input / rate,
            cached_input=None
            if self.cached_input is None
            else self.cached_input / rate,
            output=self.output / rate,
            discount=self.discount,
        )


PRICES: dict[str, Price] = {
    model.lower(): Price(name=model, **price) for model, price in _PRICES_USD.items()
}

LONG_CONTEXT_PRICES: dict[str, Price] = {
    model: Price(
        name=model,
        input=price.input * 2,
        cached_input=(None if price.cached_input is None else price.cached_input * 2),
        output=price.output * 1.5,
    )
    for model, price in PRICES.items()
    if model in _TIERED_PRICES_USD
}

# Additional token rates for multimodal requests.
TEXT_PRICES = {
    model: Price(name=model, input=rate, cached_input=cached, output=output)
    for model, (rate, cached, output) in {
        **{model.value: (5.00, 1.25, 0.00) for model in _IMAGE_MODELS},
        AM.gpt_realtime_2_1: (4.00, 0.40, 24.00),
        AM.gpt_realtime_2_1_mini: (0.60, 0.06, 2.40),
        AM.gpt_realtime_1_5: (4.00, 0.40, 16.00),
        AM.gpt_audio_1_5: (2.50, None, 10.00),
    }.items()
}
IMAGE_PRICES: dict[str, Price] = {
    model: Price(name=model, input=rate, cached_input=cached, output=0)
    for model, (rate, cached) in {
        AM.gpt_realtime_2_1: (5.00, 0.50),
        AM.gpt_realtime_2_1_mini: (0.80, 0.08),
        AM.gpt_realtime_1_5: (5.00, 0.50),
    }.items()
}


def get_price(model: str, prices: dict[str, Price] = PRICES) -> Price:
    """Look up a model price without case sensitivity.

    Args:
        model: Model name.

    Returns:
        The model price.

    Raises:
        NotImplementedError: The model has no listed price.
        ValueError: The model name is blank or is not a string.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a nonempty string.")
    try:
        return prices[model.strip().lower()]
    except KeyError:
        raise NotImplementedError(
            f"No token price is listed for model '{model}'."
        ) from None


def calculate_token_cost(
    model: str,
    input_tokens: int,
    output_tokens: int = 0,
    cached_input_tokens: int = 0,
    currency: str = Currency.USD,
) -> float:
    """Calculate the cost of one model call.

    Args:
        model: Model name.
        input_tokens: Total input count, including cached tokens.
        cached_input_tokens: Cached tokens within the total input count.
        output_tokens: Completion token count.
        currency: The currency code for the cost calculation.

    Returns:
        The total cost in the specified currency.

    Raises:
        NotImplementedError: The model has no listed price.
        ValueError: A count is invalid or cached usage has no listed rate.
    """
    check_non_negative_int(input_tokens)
    check_non_negative_int(output_tokens, "output_tokens")
    check_non_negative_int(cached_input_tokens, "cached_input_tokens")
    if cached_input_tokens > input_tokens:
        raise ValueError("Cached input tokens cannot exceed input tokens.")
    curr = Currency(currency)
    price = get_price(model)
    if input_tokens > 272_000 and price.name in LONG_CONTEXT_PRICES:
        price = LONG_CONTEXT_PRICES[price.name]
    if cached_input_tokens and price.cached_input is None:
        raise ValueError(f"No cached input price is listed for model '{model}'.")
    total = (
        _calc_price(input_tokens - cached_input_tokens, price.input)
        + _calc_price(output_tokens, price.output)
        + _calc_price(cached_input_tokens, price.cached_input)
    )
    total /= price.discount
    check_finite_number(total, "Token cost")
    return convert_currency(total, currency=curr)


def convert_currency(
    amount_usd: float,
    *,
    currency: str,
    rates: dict[str, float] | dict[Currency, float] = FX_RATES,
) -> float:
    """Convert a US dollar amount into another currency.

    Args:
        amount_usd: Amount in US dollars.
        currency: Target currency code.
        rates: Exchange rates mapping currencies to their USD conversion rate.
            Defaults to fixed FX rates for USD, GBP, and EUR.

    Returns:
        The amount in the target currency.

    Raises:
        KeyError: The currency is not in rates.
        ZeroDivisionError: The exchange rate for the currency is zero.
    """
    check_finite_number(amount_usd, "amount_usd", minimum=-float("inf"))
    currency = Currency(currency)
    if currency not in rates:
        raise KeyError(f"Exchange rate for currency '{currency}' is not available.")
    rate = rates[currency]
    check_finite_number(rate, "Exchange rate")
    if rate == 0:
        raise ZeroDivisionError(f"Exchange rate for currency '{currency}' is zero.")
    converted = amount_usd / rate
    check_finite_number(converted, "Converted amount", minimum=-float("inf"))
    return converted
