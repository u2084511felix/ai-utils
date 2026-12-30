"""Provider clients, replies, retries, and usage accounting."""

import logging
import os
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import StrEnum
from inspect import signature
from types import SimpleNamespace
from typing import Any

from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel, SkipValidation

from .budget import SpendBudget, TokenUsage
from .exceptions import BudgetExceededError, CallCancelledError, InitializationError
from .models import Vendor
from .retries import (
    AttemptRecord,
    RequestRunner,
    RetryPolicy,
    make_request_runner,
    make_retry_policy,
)
from .schemas import validate_model, validate_schema


class InputType(StrEnum):
    JSON = "json"
    PYDANTIC = "pydantic"


type ClientType = type[OpenAI | AsyncOpenAI]
type ClientInstance = OpenAI | AsyncOpenAI


class EnvNames(StrEnum):
    GEMINI_API_KEY = "GEMINI_API_KEY"
    BRAVE_API_KEY = "BRAVE_API_KEY"
    OPENAI_API_KEY = "OPENAI_API_KEY"


def _make_sdk(client_type, *, api_key, base_url=None):
    if not api_key:
        raise InitializationError("api_key must be provided.")
    try:
        return client_type(api_key=api_key, base_url=base_url, max_retries=0)
    except Exception as error:
        raise InitializationError(
            f"Failed to instantiate client type: {error}"
        ) from error


def _vendor_kwargs(vendor):
    match vendor:
        case Vendor.OPENAI:
            key, url = EnvNames.OPENAI_API_KEY, None
        case Vendor.GOOGLE:
            key, url = (
                EnvNames.GEMINI_API_KEY,
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            )
        case Vendor.BRAVE:
            key, url = EnvNames.BRAVE_API_KEY, "https://api.search.brave.com/res/v1"
        case _:
            raise ValueError(f"Unsupported vendor: {vendor}")
    value = os.getenv(key)
    if not value:
        raise OSError(f"API key for {vendor} not found in environment.")
    return {"api_key": value, "base_url": url}


def make_google_client() -> ClientInstance:
    """Create a synchronous Google transport with SDK retries disabled."""
    return _make_sdk(OpenAI, **_vendor_kwargs(Vendor.GOOGLE))


def make_brave_client() -> ClientInstance:
    """Create a synchronous Brave transport with SDK retries disabled."""
    return _make_sdk(OpenAI, **_vendor_kwargs(Vendor.BRAVE))


def make_openai_client() -> ClientInstance:
    """Create a synchronous OpenAI transport with SDK retries disabled."""
    return _make_sdk(OpenAI, **_vendor_kwargs(Vendor.OPENAI))


def make_async_openai_client() -> ClientInstance:
    """Create an asynchronous OpenAI transport with SDK retries disabled."""
    return _make_sdk(AsyncOpenAI, **_vendor_kwargs(Vendor.OPENAI))


@dataclass(frozen=True)
class ClientReply:
    """Provider output and explicitly reported usage.

    Attributes:
        content: Text or tool calls returned by the provider.
        usage: Reported counts. Required for successful replies.
        error: Original failure for an unsuccessful reply.
        response: Complete provider response.
        parsed: Pydantic output when the parsing API is used.
        attempts: Records for all transport attempts, in call order.
        cost_usd: Confirmed cost for all attempts in this request.
        unresolved_usd: Cost estimates for attempts without reported usage.
    """

    content: Any = ""
    usage: TokenUsage | None = None
    error: Exception | None = None
    response: Any = None
    parsed: BaseModel | None = None
    attempts: tuple[AttemptRecord, ...] = ()
    cost_usd: float = 0.0
    unresolved_usd: float = 0.0

    def __post_init__(self):
        if self.error is None and not isinstance(self.usage, TokenUsage):
            raise ValueError("Successful replies require explicit TokenUsage.")


_USAGE_ATTRS = (
    "input_tokens_details",
    "prompt_tokens_details",
    "output_tokens_details",
    "completion_tokens_details",
)


def _get_usage(response) -> TokenUsage | None:
    usage = getattr(response, "usage", None)
    if isinstance(response, Exception):
        body = getattr(response, "body", None)
        if usage is None and isinstance(body, dict):
            usage = body.get("usage")
        http_response = getattr(response, "response", None)
        if usage is None and http_response is not None:
            try:
                body = http_response.json()
            except ValueError:
                body = None
            if isinstance(body, dict):
                usage = body.get("usage")
        if usage is None:
            return None
    if isinstance(usage, TokenUsage):
        return usage
    if isinstance(usage, dict):
        usage = SimpleNamespace(**usage)
        for name in _USAGE_ATTRS:
            details = getattr(usage, name, None)
            if isinstance(details, dict):
                setattr(usage, name, SimpleNamespace(**details))
    if usage is None:
        raise RuntimeError("The model provider did not report token usage.")
    responses = hasattr(usage, "input_tokens")
    embedding = hasattr(response, "data")
    details = getattr(
        usage,
        "output_tokens_details" if responses else "completion_tokens_details",
        None,
    )
    input_details = getattr(
        usage, "input_tokens_details" if responses else "prompt_tokens_details", None
    )
    return TokenUsage(
        input_tokens=usage.input_tokens if responses else usage.prompt_tokens,
        output_tokens=0
        if embedding
        else usage.output_tokens
        if responses
        else usage.completion_tokens,
        cached_input_tokens=(getattr(input_details, "cached_tokens", 0) or 0)
        if input_details is not None
        else 0,
        reasoning_tokens=(getattr(details, "reasoning_tokens", 0) or 0)
        if details is not None
        else 0,
    )


def _parse_response(response):
    if response is None:
        return ClientReply(error=RuntimeError("No response received from the model."))
    if isinstance(response, Exception):
        return ClientReply(error=response)
    if hasattr(response, "output"):
        content = getattr(response, "output_text", "")
        if not content:
            content = [
                item
                for item in response.output
                if getattr(item, "type", None) == "function_call"
            ] or ""
        return ClientReply(
            content=content,
            usage=_get_usage(response),
            response=response,
            parsed=getattr(response, "output_parsed", None),
        )
    choices = getattr(response, "choices", None)
    if not choices:
        return ClientReply(
            error=RuntimeError("No choices returned from the model."), response=response
        )
    message = choices[0].message
    content = message.tool_calls or message.content
    error = (
        RuntimeError("The model provider returned no content.")
        if content is None
        else None
    )
    return ClientReply(
        content=content or "",
        usage=_get_usage(response),
        error=error,
        response=response,
        parsed=getattr(message, "parsed", None),
    )


@dataclass
class Client:
    """Apply retry and budget contracts to injected SDK transports.

    Attributes:
        async_client: Asynchronous SDK client with max_retries set to zero.
        client: Synchronous SDK client with max_retries set to zero.
        vendor: Provider for the injected pair.
        logger: Request logger.
        retry_policy: Library retry limits.
        budget: Optional shared budget.
        runner_func: Factory for request runners.
    """

    async_client: ClientInstance
    client: ClientInstance
    vendor: Vendor = Vendor.OPENAI
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger(__name__))
    retry_policy: SkipValidation[RetryPolicy] = field(default_factory=make_retry_policy)
    budget: SkipValidation[SpendBudget] | None = None
    runner_func: Callable[..., RequestRunner] = make_request_runner

    def set_vendor(self, vendor: str):
        """Select a provider and replace this client's transports.

        Args:
            vendor: Provider name.

        Raises:
            ValueError: The provider name is unsupported.
        """
        selected = Vendor(vendor.lower())
        match selected:
            case Vendor.OPENAI:
                sync = make_openai_client()
            case Vendor.GOOGLE:
                sync = make_google_client()
            case Vendor.BRAVE:
                sync = make_brave_client()
        asynchronous = make_async_openai_client()
        if sync is None:
            raise RuntimeError(f"Sync client not available for {selected}.")
        if asynchronous is None:
            raise RuntimeError(f"Async client not available for {selected}.")
        self.client, self.async_client, self.vendor = sync, asynchronous, selected

    def _runner(self):
        runner = self.runner_func(
            policy=self.retry_policy,
            budget=self.budget,
        )
        return runner

    def _request(self, operation, params, input_tokens, cancel, verbose):
        params = deepcopy(params)
        _validate_request(operation, params)
        runner = self._runner()
        runner.validate(input_tokens, cancel)
        try:
            response = runner.run_sync(
                lambda: operation(**params),
                model=params.get("model"),
                input_tokens=input_tokens,
                cancel=cancel,
                usage=_get_usage,
            )
        except (BudgetExceededError, CallCancelledError):
            raise
        except Exception as e:
            return self._reply(ClientReply(error=e), runner)
        if verbose:
            self.logger.debug(response.model_dump() if "input" in params else response)
        return self._reply(_parse_response(response), runner)

    async def _arequest(self, operation, params, input_tokens, cancel, verbose):
        params = deepcopy(params)
        _validate_request(operation, params)
        runner = self._runner()
        runner.validate(input_tokens, cancel)
        try:
            response = await runner.run(
                lambda: operation(**params),
                model=params.get("model"),
                input_tokens=input_tokens,
                cancel=cancel,
                usage=_get_usage,
            )
        except (BudgetExceededError, CallCancelledError):
            raise
        except Exception as e:
            return self._reply(ClientReply(error=e), runner)
        if verbose:
            self.logger.debug(response.model_dump() if "input" in params else response)
        return self._reply(_parse_response(response), runner)

    def _reply(self, reply, runner):
        return replace(
            reply,
            attempts=runner.attempts,
            cost_usd=runner.cost_usd,
            unresolved_usd=runner.unresolved_usd,
        )

    def responses_create(
        self,
        prompt=None,
        *,
        model,
        tools=None,
        verbose=False,
        input_tokens=None,
        cancel=None,
        **kwargs,
    ):
        """Request a Responses reply with optional accounting and cancellation."""
        params = _response_params(prompt, model, tools, kwargs)
        return self._request(
            self.client.responses.create, params, input_tokens, cancel, verbose
        )

    async def async_responses_create(
        self,
        prompt=None,
        *,
        model,
        tools=None,
        verbose=False,
        input_tokens=None,
        cancel=None,
        **kwargs,
    ):
        """Request an asynchronous Responses reply."""
        params = _response_params(prompt, model, tools, kwargs)
        return await self._arequest(
            self.async_client.responses.create, params, input_tokens, cancel, verbose
        )

    def chat_completions_body(
        self,
        params,
        verbose=False,
        input_type=InputType.JSON,
        *,
        input_tokens=None,
        cancel=None,
    ):
        """Request chat output through the create or parsing API."""
        kind = InputType(input_type)
        if kind == InputType.PYDANTIC:
            _validate_parse(params)
        operation = (
            self.client.chat.completions.parse
            if kind == InputType.PYDANTIC
            else self.client.chat.completions.create
        )
        return self._request(operation, params, input_tokens, cancel, verbose)

    async def async_chat_completions_body(
        self,
        params,
        verbose=False,
        input_type=InputType.JSON,
        *,
        input_tokens=None,
        cancel=None,
    ):
        """Request asynchronous chat output through the create or parsing API."""
        kind = InputType(input_type)
        if kind == InputType.PYDANTIC:
            _validate_parse(params)
            op = self.async_client.chat.completions.parse
        else:
            op = self.async_client.chat.completions.create
        return await self._arequest(op, params, input_tokens, cancel, verbose)

    def chat_completions(
        self, params, verbose=False, *, input_tokens=None, cancel=None
    ):
        """Request chat output with per-attempt accounting."""
        return self._request(
            self.client.chat.completions.create, params, input_tokens, cancel, verbose
        )

    async def async_chat_completions(
        self, params, verbose=False, *, input_tokens=None, cancel=None
    ):
        """Request asynchronous chat output with per-attempt accounting."""
        return await self._arequest(
            self.async_client.chat.completions.create,
            params,
            input_tokens,
            cancel,
            verbose,
        )

    async def make_embeddings(
        self,
        input,
        model,
        encoding_format,
        dimensions,
        *,
        input_tokens=None,
        cancel=None,
    ):
        """Request an embedding with the client retry policy."""
        params = {
            "input": input,
            "model": model,
            "encoding_format": encoding_format,
            "dimensions": dimensions,
        }
        runner = self._runner()
        runner.validate(input_tokens, cancel)
        try:
            response = await runner.run(
                lambda: self.async_client.embeddings.create(**params),
                model=model,
                input_tokens=input_tokens,
                cancel=cancel,
                usage=_get_usage,
            )
        except (BudgetExceededError, CallCancelledError):
            raise
        except Exception as e:
            return e
        _get_usage(response)
        return response.data[0].embedding


def _response_params(prompt, model, tools, kwargs):
    if "input" in kwargs:
        if prompt is not None:
            raise TypeError("Supply either prompt or input, not both.")
        prompt = kwargs.pop("input")
    if tools is not None:
        kwargs["tools"] = tools
    return dict(input=prompt, model=model, **kwargs)


def _validate_request(operation, params):
    signature(operation).bind(**params)
    response_format = params.get("response_format")
    if isinstance(response_format, type):
        validate_model(response_format)
    elif (
        isinstance(response_format, dict)
        and response_format.get("type") == "json_schema"
    ):
        validate_schema(response_format.get("json_schema"))


def _validate_parse(params):
    validate_model(params.get("response_format"))
    for tool in params.get("tools", []):
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("Pydantic parsing requires strict function tools.")
        function = tool.get("function")
        if not isinstance(function, dict) or function.get("strict") is not True:
            raise ValueError("Pydantic parsing requires strict function tools.")


def make_client(
    vendor: str | Vendor = Vendor.OPENAI,
    client: ClientInstance | None = None,
    async_client: ClientInstance | None = None,
    logger: logging.Logger = logging.getLogger(__name__),
    runner_func=make_request_runner,
    retry_policy: dict | RetryPolicy = make_retry_policy(),
    budget: SpendBudget | None = None,
) -> Client:
    """Create a client with one retry owner and an optional shared budget.

    Args:
        vendor: Provider for the SDK transport pair.
        client: Synchronous SDK client, or None to create one.
        async_client: Asynchronous SDK client, or None to create one.
        logger: Request logger.
        retry_policy: Retry limits after the initial attempt.
        budget: Shared capacity and spend budget.
        runner_func: Factory for request runners.

    Returns:
        The configured client.

    Raises:
        ValueError: Injected transports permit SDK retries.
    """
    vendor = Vendor(vendor.lower())
    for c in (client, async_client):
        if c is None:
            continue
        if type(getattr(c, "max_retries", None)) is not int or c.max_retries != 0:
            raise ValueError("Injected SDK clients must have max_retries=0.")

    if isinstance(retry_policy, dict):
        try:
            retry_policy = make_retry_policy(**retry_policy)
        except Exception as e:
            raise ValueError(
                f"Failed to create retry policy from dictionary: {e}"
            ) from e

    if client is None:
        client = _make_sdk(OpenAI, **_vendor_kwargs(vendor))
    if async_client is None:
        async_client = _make_sdk(AsyncOpenAI, **_vendor_kwargs(vendor))
    try:
        return Client(
            client=client,
            async_client=async_client,
            vendor=vendor,
            logger=logger,
            retry_policy=retry_policy,
            budget=budget,
            runner_func=runner_func,
        )
    except RuntimeError as e:
        raise InitializationError(
            f"Failed to make client for vendor {vendor}: {e}"
        ) from e
