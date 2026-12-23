import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from llm_response import (
    CONNECTION_ERROR,
    HTTP_ERROR,
    INVALID_INNER_JSON,
    INVALID_OUTER_JSON,
    INVALID_RESPONSE_TYPE,
    MISSING_RESPONSE_FIELD,
    TIMEOUT_ERROR,
    LLMResponseError,
    call_ollama_json,
)


ROOT = Path(__file__).resolve().parents[1]


def load_microsoft_rag_without_embeddings():
    fake_sentence_search = types.ModuleType("microsoft_sentence_search")
    fake_sentence_search.rank_sentences = lambda question: []

    with patch.dict(sys.modules, {"microsoft_sentence_search": fake_sentence_search}):
        spec = importlib.util.spec_from_file_location(
            "microsoft_rag_tested",
            ROOT / "microsoft_rag.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def load_executive_summary_without_rag():
    fake_business = types.ModuleType("business_intelligence_agent")
    fake_business.generate_business_insights = lambda analysis: {}

    fake_extraction = types.ModuleType("financial_extraction_agent")
    fake_extraction.extract_financial_data = lambda year: {}

    fake_analysis = types.ModuleType("financial_analysis_agent")
    fake_analysis.analyze_financial_data = lambda current, previous: {}

    fake_modules = {
        "business_intelligence_agent": fake_business,
        "financial_extraction_agent": fake_extraction,
        "financial_analysis_agent": fake_analysis
    }

    with patch.dict(sys.modules, fake_modules):
        spec = importlib.util.spec_from_file_location(
            "executive_summary_tested",
            ROOT / "executive_summary_agent.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


class OllamaHelperTests(unittest.TestCase):

    @patch("llm_response.requests.post")
    def test_successful_response(self, post):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "response": json.dumps({"command": "revenue 2026"})
        }
        post.return_value = response

        result = call_ollama_json("test prompt")

        self.assertEqual(result, {"command": "revenue 2026"})
        post.assert_called_once()

    @patch("llm_response.requests.post")
    def test_connection_error(self, post):
        post.side_effect = requests.exceptions.ConnectionError("offline")

        with self.assertRaises(LLMResponseError) as raised:
            call_ollama_json("test prompt")

        self.assertEqual(raised.exception.category, CONNECTION_ERROR)

    @patch("llm_response.requests.post")
    def test_timeout(self, post):
        post.side_effect = requests.exceptions.Timeout("slow")

        with self.assertRaises(LLMResponseError) as raised:
            call_ollama_json("test prompt")

        self.assertEqual(raised.exception.category, TIMEOUT_ERROR)

    @patch("llm_response.requests.post")
    def test_http_error(self, post):
        response = Mock()
        response.raise_for_status.side_effect = requests.exceptions.HTTPError("500")
        post.return_value = response

        with self.assertRaises(LLMResponseError) as raised:
            call_ollama_json("test prompt")

        self.assertEqual(raised.exception.category, HTTP_ERROR)

    @patch("llm_response.requests.post")
    def test_invalid_outer_json(self, post):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.side_effect = requests.exceptions.JSONDecodeError("bad", "", 0)
        post.return_value = response

        with self.assertRaises(LLMResponseError) as raised:
            call_ollama_json("test prompt")

        self.assertEqual(raised.exception.category, INVALID_OUTER_JSON)

    @patch("llm_response.requests.post")
    def test_invalid_inner_json(self, post):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"response": "not json"}
        post.return_value = response

        with self.assertRaises(LLMResponseError) as raised:
            call_ollama_json("test prompt")

        self.assertEqual(raised.exception.category, INVALID_INNER_JSON)

    @patch("llm_response.requests.post")
    def test_missing_response_field(self, post):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {}
        post.return_value = response

        with self.assertRaises(LLMResponseError) as raised:
            call_ollama_json("test prompt")

        self.assertEqual(raised.exception.category, MISSING_RESPONSE_FIELD)

    @patch("llm_response.requests.post")
    def test_incorrect_outer_and_inner_types(self, post):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = []
        post.return_value = response

        with self.assertRaises(LLMResponseError) as raised:
            call_ollama_json("test prompt")

        self.assertEqual(raised.exception.category, INVALID_RESPONSE_TYPE)

        response.json.return_value = {"response": []}
        with self.assertRaises(LLMResponseError) as raised:
            call_ollama_json("test prompt")

        self.assertEqual(raised.exception.category, INVALID_RESPONSE_TYPE)


class CallerValidationTests(unittest.TestCase):

    @patch("query_router.call_ollama_json")
    def test_query_router_success_and_null_command(self, ollama):
        import query_router

        ollama.return_value = {"command": "revenue 2026"}
        self.assertEqual(
            query_router.route_question("What was revenue in 2026?"),
            "revenue 2026"
        )

        ollama.return_value = {"command": None}
        self.assertIsNone(
            query_router.route_question("What is the weather?")
        )

    @patch("query_router.call_ollama_json")
    def test_query_router_rejects_incorrect_command_type(self, ollama):
        import query_router

        ollama.return_value = {"command": ["revenue", "2026"]}
        self.assertIsNone(
            query_router.route_question("What was revenue in 2026?")
        )

    @patch("query_router.call_ollama_json")
    def test_query_router_distinguishes_service_failure(self, ollama):
        import query_router

        ollama.side_effect = LLMResponseError(CONNECTION_ERROR, "Unavailable")

        with self.assertRaises(LLMResponseError):
            query_router.route_question("What was revenue in 2026?")

    def test_executive_summary_selected_ids_schema(self):
        summary = load_executive_summary_without_rag()
        insights = {"Topic": "Revenue evidence [R1]."}

        with patch.object(
            summary,
            "call_ollama_json",
            return_value={"selected_ids": "R1"}
        ):
            with self.assertRaises(ValueError):
                summary.generate_llm_summary(insights)

        with patch.object(
            summary,
            "call_ollama_json",
            return_value={"selected_ids": ["R1"]}
        ):
            answer = summary.generate_llm_summary(insights)

        self.assertIn("R1", answer)

    def test_microsoft_rag_citation_validation(self):
        rag = load_microsoft_rag_without_embeddings()

        results = [{"text": "A sentence"}]
        self.assertTrue(rag.validate_citations("Answer [S1].", results))
        self.assertFalse(rag.validate_citations("Answer [S2].", results))
        self.assertFalse(rag.validate_citations("Answer without a citation.", results))

    def test_microsoft_rag_sentence_id_schema(self):
        rag = load_microsoft_rag_without_embeddings()

        with patch.object(
            rag,
            "call_ollama_json",
            return_value={"sentence_ids": [1, "2"]}
        ):
            answer = rag.generate_answer(
                "What was revenue?",
                "[S1]\nText: Revenue was 100 million.",
                [{
                    "text": "Revenue was 100 million.",
                    "source": "Annual Report",
                    "pdf_page": 1
                }]
            )

        self.assertIn("[S1]", answer)

    def test_langchain_parser_failure(self):
        from langchain_core.exceptions import OutputParserException
        import langchain_router

        with patch.object(langchain_router, "chain") as chain:
            chain.invoke.side_effect = OutputParserException("bad parser output")

            with self.assertRaises(LLMResponseError) as raised:
                langchain_router.route_with_langchain("What was revenue in 2026?")

        self.assertEqual(raised.exception.category, INVALID_INNER_JSON)

    def test_langchain_service_failure(self):
        import langchain_router

        with patch.object(langchain_router, "chain") as chain:
            chain.invoke.side_effect = requests.exceptions.ConnectionError("offline")

            with self.assertRaises(LLMResponseError) as raised:
                langchain_router.route_with_langchain("What was revenue in 2026?")

        self.assertEqual(raised.exception.category, CONNECTION_ERROR)

    def test_langchain_successful_command(self):
        import langchain_router

        with patch.object(langchain_router, "chain") as chain:
            chain.invoke.return_value = {"command": "revenue 2026"}

            self.assertEqual(
                langchain_router.route_with_langchain("What was revenue in 2026?"),
                "revenue 2026"
            )

    def test_existing_financial_command_validation(self):
        from financial_analysis import calculate_financial_answer

        answer = calculate_financial_answer("revenue 2026")
        self.assertIn("Revenue in 2026:", answer)
        self.assertIn("Sources:", answer)


if __name__ == "__main__":
    unittest.main()
