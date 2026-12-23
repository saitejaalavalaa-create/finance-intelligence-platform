import json

import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:1.5b"


class LLMResponseError(requests.exceptions.RequestException):
    """A safe, categorized failure from an Ollama response."""

    def __init__(self, category, message):
        super().__init__(message)
        self.category = category


CONNECTION_ERROR = "connection_error"
TIMEOUT_ERROR = "timeout"
HTTP_ERROR = "http_error"
INVALID_OUTER_JSON = "invalid_outer_json"
INVALID_INNER_JSON = "invalid_inner_json"
MISSING_RESPONSE_FIELD = "missing_response_field"
INVALID_RESPONSE_TYPE = "invalid_response_type"


def call_ollama_json(prompt, timeout=120):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0
        }
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=timeout
        )
    except requests.exceptions.Timeout as error:
        raise LLMResponseError(
            TIMEOUT_ERROR,
            "The Ollama request timed out."
        ) from error
    except requests.exceptions.ConnectionError as error:
        raise LLMResponseError(
            CONNECTION_ERROR,
            "The Ollama service is unavailable."
        ) from error
    except requests.exceptions.RequestException as error:
        raise LLMResponseError(
            HTTP_ERROR,
            "The Ollama service request failed."
        ) from error

    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as error:
        raise LLMResponseError(
            HTTP_ERROR,
            "The Ollama service returned an HTTP error."
        ) from error

    try:
        outer_response = response.json()
    except (ValueError, RecursionError) as error:
        raise LLMResponseError(
            INVALID_OUTER_JSON,
            "The Ollama service returned malformed JSON."
        ) from error

    if not isinstance(outer_response, dict):
        raise LLMResponseError(
            INVALID_RESPONSE_TYPE,
            "The Ollama service returned an unexpected response."
        )

    if "error" in outer_response or outer_response.get("done", True) is not True:
        raise LLMResponseError(
            INVALID_RESPONSE_TYPE, "Ollama did not complete the request."
        )

    inner_response = outer_response.get("response")

    if "response" not in outer_response:
        raise LLMResponseError(
            MISSING_RESPONSE_FIELD,
            "The Ollama response did not contain the expected field."
        )

    if not isinstance(inner_response, str):
        raise LLMResponseError(
            INVALID_RESPONSE_TYPE,
            "The Ollama response field has an unexpected type."
        )

    try:
        parsed_response = json.loads(inner_response)
    except (ValueError, RecursionError) as error:
        raise LLMResponseError(
            INVALID_INNER_JSON,
            "The model returned malformed JSON."
        ) from error

    if not isinstance(parsed_response, dict):
        raise LLMResponseError(
            INVALID_RESPONSE_TYPE,
            "The model returned an unexpected JSON type."
        )

    return parsed_response
