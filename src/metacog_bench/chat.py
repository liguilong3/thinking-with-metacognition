"""Optional, stateless chat-completions transport using the standard library."""

import json
import math
import os
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class ChatModel:
    """Send each trial to an explicitly configured chat-completions endpoint.

    The endpoint is the full request URL. A server with a different schema
    can use the same benchmark through a plain Python callable.
    """

    def __init__(
        self,
        model: str,
        endpoint: str,
        *,
        api_key: str | None = None,
        temperature: float | None = None,
        timeout: float = 90.0,
        options: dict | None = None,
    ):
        location = urlsplit(endpoint)
        if not model.strip() or not location.hostname or location.scheme not in ("http", "https"):
            raise ValueError("Supply a model name and a full HTTP(S) endpoint")
        if location.username is not None or location.password is not None or location.fragment:
            raise ValueError("Pass credentials separately from the endpoint")
        if (
            api_key
            and location.scheme == "http"
            and location.hostname not in ("localhost", "127.0.0.1", "::1")
        ):
            raise ValueError("Use HTTPS when sending a key to a remote server")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive")
        self._body = dict(options or {})
        if {"messages", "model", "stream", "temperature", "n", "api_key"} & self._body.keys():
            raise ValueError("Reserved request fields cannot be supplied in options")
        if temperature is not None:
            if not math.isfinite(temperature) or temperature < 0:
                raise ValueError("temperature must be finite and nonnegative")
            self._body["temperature"] = temperature
        self.name = model
        self.temperature = temperature
        self._endpoint = endpoint
        self._timeout = timeout
        self._key = api_key
        self._client = build_opener(_NoRedirect())

    @classmethod
    def from_env(cls, **kwargs):
        """Read METACOG_MODEL, METACOG_ENDPOINT and optional METACOG_API_KEY."""
        if not os.getenv("METACOG_MODEL") or not os.getenv("METACOG_ENDPOINT"):
            raise ValueError("Set METACOG_MODEL and METACOG_ENDPOINT first")
        return cls(
            os.environ["METACOG_MODEL"],
            os.environ["METACOG_ENDPOINT"],
            api_key=os.getenv("METACOG_API_KEY"),
            **kwargs,
        )

    def __call__(self, messages: list[dict[str, str]]) -> str:
        body = json.dumps(
            dict(self._body, model=self.name, messages=messages, stream=False), allow_nan=False
        ).encode()
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = "Bearer " + self._key
        request = Request(self._endpoint, data=body, headers=headers, method="POST")
        with self._client.open(request, timeout=self._timeout) as response:
            message = json.load(response)["choices"][0]["message"]
        answer = message["content"]
        if not isinstance(answer, str):
            # Malformed server responses are reported as invalid payloads.
            raise ValueError("Expected text in the final message")  # noqa: TRY004
        return answer
