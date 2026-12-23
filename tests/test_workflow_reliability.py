import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
import requests
from langgraph.types import Command
from ollama import ResponseError

import financial_report_workflow as report
import langgraph_assistant as assistant
import microsoft_rag as rag
from financial_analysis import calculate_financial_answer
from langchain_router import route_with_langchain
from llm_response import LLMResponseError, call_ollama_json


def config():
    return {"configurable": {"thread_id": str(uuid4())}}


EVIDENCE = {
    "text": "Revenue increased.", "source": "report.pdf",
    "pdf_page": 1, "chunk_id": 2
}


class ServiceTests(unittest.TestCase):
    @patch("llm_response.requests.post")
    def test_invalid_payloads(self, post):
        response = Mock()
        post.return_value = response
        for payload in ({"response": "[]"}, {"response": "null"},
                        {"response": "{}", "done": False},
                        {"response": "{}", "error": "server failure"}):
            with self.subTest(payload=payload), self.assertRaises(LLMResponseError) as error:
                response.json.return_value = payload
                call_ollama_json("prompt", timeout=3)
            self.assertEqual(error.exception.category, "invalid_response_type")
            self.assertEqual(post.call_args.kwargs["timeout"], 3)

    @patch("langchain_router.chain")
    def test_transport_categories(self, chain):
        for failure, category in (
            (requests.ConnectTimeout(), "timeout"),
            (httpx.ReadTimeout("slow"), "timeout"),
            (ConnectionError(), "connection_error"),
            (httpx.ConnectError("offline"), "connection_error"),
            (ResponseError("busy", 503), "http_error"),
        ):
            chain.invoke.side_effect = failure
            with self.subTest(failure=failure), self.assertRaises(LLMResponseError) as error:
                route_with_langchain("revenue 2026")
            self.assertEqual(error.exception.category, category)

    @patch("microsoft_rag.rank_sentences", return_value=[EVIDENCE])
    @patch("microsoft_rag.call_ollama_json")
    def test_evidence_selection(self, model, search):
        for ids, status in (([], "insufficient_evidence"), ([False, 9], "validation_failed"),
                            (None, "validation_failed"), ([1], "success")):
            with self.subTest(ids=ids):
                model.return_value = {"sentence_ids": ids}
                self.assertEqual(rag.get_rag_response("why")["status"], status)
        model.side_effect = LLMResponseError("timeout", "slow")
        result = rag.get_rag_response("why")
        self.assertEqual(result["status"], "llm_service_error")
        self.assertEqual(result["error_category"], "timeout")

    @patch("microsoft_rag.call_ollama_json")
    @patch("microsoft_rag.rank_sentences")
    def test_retrieval_failure_and_empty_search(self, search, model):
        search.side_effect = [FileNotFoundError(), RuntimeError(), []]
        for status in ("retrieval_error", "retrieval_error", "insufficient_evidence"):
            self.assertEqual(rag.get_rag_response("why")["status"], status)
        model.assert_not_called()


def records(revenue=100):
    base = {"company": "Microsoft", "unit": "million USD", "fiscal_year": 2026,
            "source": "report.pdf", "pdf_page": 1}
    return [
        dict(base, metric="Total revenue", value=revenue),
        dict(base, metric="Operating income", value=-5),
        dict(base, metric="Net income", value=-10),
    ]


class FinancialTests(unittest.TestCase):
    @patch("financial_analysis.load_records")
    def test_negative_income_is_a_valid_loss(self, load):
        load.return_value = records()
        self.assertIn("-5.00%", calculate_financial_answer("operating margin 2026"))
        self.assertIn("-10.00%", calculate_financial_answer("net profit margin 2026"))
        self.assertEqual(load.call_count, 2)

    @patch("financial_analysis.load_records")
    def test_invalid_margin_denominators(self, lookup):
        for metric in ("operating margin", "net profit margin"):
            for value in (0, -1, None, True, float("inf"), float("nan"), "100"):
                lookup.return_value = records(value)
                expected = (r"^Revenue must be positive\.$" if value in (0, -1)
                            else r"^Invalid value for Total revenue\.$")
                with self.subTest(metric=metric, value=value), self.assertRaisesRegex(ValueError, expected):
                    calculate_financial_answer(f"{metric} 2026")

    @patch("financial_analysis.open", side_effect=FileNotFoundError())
    def test_missing_records(self, load):
        result = assistant.graph.invoke({"question": "revenue 2026"})
        self.assertEqual(result["status"], "failed")

    @patch("langgraph_assistant.get_rag_response")
    @patch("langgraph_assistant.route_with_langchain")
    def test_missing_question(self, route, search):
        for state in ({}, {"question": " "}, {"question": 123}):
            self.assertEqual(assistant.graph.invoke(state)["status"], "failed")
        route.assert_not_called()
        search.assert_not_called()

    @patch("langgraph_assistant.calculate_financial_answer")
    @patch("langgraph_assistant.route_with_langchain", side_effect=LLMResponseError("timeout", "slow"))
    def test_failed_router(self, route, calculate):
        result = assistant.graph.invoke({"question": "What was revenue in 2026?"})
        self.assertEqual(result["status"], "llm_service_error")
        calculate.assert_not_called()


class ReportTests(unittest.TestCase):
    def run_report(self):
        return report.graph.invoke({"fiscal_year": 2026}, config())

    @patch("financial_report_workflow.extract_financial_data")
    def test_invalid_year(self, extract):
        for state in ({}, {"fiscal_year": True}, {"fiscal_year": "2026"}):
            self.assertEqual(report.graph.invoke(state, config())["status"], "failed")
        extract.assert_not_called()

    def test_missing_node_inputs(self):
        for node, status in ((report.analysis_node, "extraction_completed"),
                             (report.research_node, "analysis_completed"),
                             (report.summary_node, "research_completed"),
                             (report.approval_node, "draft")):
            with self.subTest(node=node):
                self.assertEqual(node({"status": status})["status"], "failed")

    @patch("financial_report_workflow.analyze_financial_data")
    def test_bad_files_stop_extraction(self, analyze):
        for content in ("{", "{}", "[]", "[{}]", "[null]"):
            with self.subTest(content=content), patch("builtins.open", unittest.mock.mock_open(read_data=content)):
                self.assertEqual(self.run_report()["status"], "failed")
        with patch("builtins.open", side_effect=FileNotFoundError()):
            self.assertEqual(self.run_report()["status"], "failed")
        analyze.assert_not_called()

    @patch("financial_report_workflow.extract_financial_data", return_value={"status": "incomplete"})
    @patch("financial_report_workflow.analyze_financial_data")
    def test_first_failure_skips_previous_year_and_analysis(self, analyze, extract):
        self.assertEqual(self.run_report()["status"], "failed")
        extract.assert_called_once_with(2026)
        analyze.assert_not_called()

    @patch("financial_report_workflow.generate_business_insights")
    @patch("financial_report_workflow.extract_financial_data")
    def test_bad_financial_values_stop_analysis(self, extract, research):
        from financial_extraction_agent import extract_financial_data
        for metric, value in (("Net income", True), ("Operating income", float("nan")),
                              ("Total revenue", 0), ("Total revenue", -10)):
            current = extract_financial_data(2026)
            current["financial_data"][metric] = value
            extract.side_effect = [current, extract_financial_data(2025)]
            self.assertEqual(self.run_report()["status"], "failed")
        research.assert_not_called()

    @patch("financial_report_workflow.generate_executive_report")
    @patch("business_intelligence_agent.get_rag_response")
    def test_outage_after_success_stops_summary(self, search, summary):
        search.side_effect = [
            {"status": "success", "answer": "A", "sources": [], "relevant_sentences": 1},
            {"status": "llm_service_error", "error_category": "timeout"}
        ]
        result = self.run_report()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["business_result"]["error_category"], "timeout")
        self.assertEqual(search.call_count, 2)
        summary.assert_not_called()

    @patch("microsoft_rag.rank_sentences", return_value=[])
    def test_no_evidence(self, search):
        result = self.run_report()
        self.assertEqual(result["business_result"]["status"], "no_evidence")
        self.assertEqual(result["status"], "failed")

    @patch("microsoft_rag.rank_sentences", return_value=[EVIDENCE])
    @patch("microsoft_rag.call_ollama_json", return_value={"sentence_ids": [1]})
    @patch("executive_summary_agent.call_ollama_json")
    def test_invalid_summary_never_interrupts(self, summary, model, search):
        summary.side_effect = [{"selected_ids": ["R99"]}, LLMResponseError("timeout", "slow")]
        for status in ("validation_failed", "failed"):
            result = self.run_report()
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["report"]["status"], status)
            self.assertNotIn("__interrupt__", result)

    @patch("microsoft_rag.rank_sentences")
    @patch("microsoft_rag.call_ollama_json", return_value={"sentence_ids": [1]})
    @patch("executive_summary_agent.call_ollama_json", return_value={"selected_ids": ["R1"]})
    def test_partial_evidence_interrupt_and_resume(self, summary, model, search):
        for decision in ("approve", "reject"):
            thread = config()
            search.side_effect = [[EVIDENCE], [], [], []]
            draft = report.graph.invoke({"fiscal_year": 2026}, thread)
            self.assertEqual(draft["business_result"]["status"], "partial_success")
            self.assertEqual(draft["__interrupt__"][0].value["report"]["status"], "draft")
            result = report.graph.invoke(Command(resume=decision), thread)
            expected = {"approve": "approved", "reject": "rejected"}[decision]
            self.assertEqual(result["status"], expected)
            self.assertEqual(result["report"]["approval_status"], expected)
        self.assertEqual(summary.call_count, 2)


class ScopeTests(unittest.TestCase):
    @patch("query_router.call_ollama_json", return_value={"command": "revenue 2026"})
    @patch("langchain_router.chain")
    def test_both_routers_and_graph(self, chain, model):
        from query_router import route_question
        chain.invoke.return_value = model.return_value
        for question in ("What was Microsoft's revenue in 2026?", "What was revenue in 2026?",
                         "What was revenue for MSFT in 2026?"):
            with self.subTest(question=question):
                self.assertEqual(route_question(question), "revenue 2026")
                self.assertEqual(route_with_langchain(question), "revenue 2026")
                result = assistant.graph.invoke({"question": question})
                self.assertEqual(result["company"], "Microsoft")
                self.assertIn("331,839", result["answer"])

    @patch("query_router.call_ollama_json")
    @patch("langchain_router.chain")
    @patch("langgraph_assistant.calculate_financial_answer")
    def test_scope_before_inference_or_calculation(self, calculate, chain, model):
        from query_router import route_question
        for question in ("What was Apple's revenue in 2026?", "AMAZON revenue 2026",
                         "Revenue for Google in 2026?", "Acme revenue 2026",
                         "Microsoft and Apple revenue 2026", "What was its revenue in 2026?",
                         "What was revenue for Microsoft vs Contoso in 2026?"):
            with self.subTest(question=question):
                self.assertIsNone(route_question(question))
                self.assertIsNone(route_with_langchain(question))
                self.assertEqual(assistant.graph.invoke({"question": question})["status"], "unsupported")
        chain.invoke.assert_not_called()
        model.assert_not_called()
        calculate.assert_not_called()

    @patch("langgraph_assistant.get_rag_response")
    def test_unsupported_skips_retrieval(self, search):
        for question in ("What is the weather today?", "What was Microsoft's EBITDA margin in 2026?",
                         "Predict Microsoft's revenue next year."):
            self.assertEqual(assistant.graph.invoke({"question": question})["status"], "unsupported")
        search.assert_not_called()


class ContractTests(unittest.TestCase):
    @patch("financial_analysis.load_records")
    def test_only_microsoft(self, load):
        other = dict(records()[0], company="Apple", value=900)
        load.return_value = [other] + records()
        self.assertIn("$100 million", calculate_financial_answer("revenue 2026"))
        load.return_value = [other]
        with self.assertRaisesRegex(ValueError, "No data"):
            calculate_financial_answer("revenue 2026")

    @patch("financial_analysis.load_records")
    def test_units_and_duplicates(self, load):
        for index in range(3):
            command = ("revenue", "operating margin", "net profit margin")[index] + " 2026"
            load.return_value = records()
            load.return_value[index]["unit"] = "billion USD"
            with self.assertRaisesRegex(ValueError, "Invalid financial unit"):
                calculate_financial_answer(command)
            load.return_value = records() + [records()[index]]
            with self.assertRaisesRegex(ValueError, "Duplicate metric"):
                calculate_financial_answer(command)

    @patch("financial_analysis.load_records")
    def test_overflow_and_nonfinite(self, load):
        load.return_value = records(1e-310) + [dict(records(1e-310)[0], fiscal_year=2025)]
        for metric in ("operating margin", "net profit margin"):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                calculate_financial_answer(metric + " 2026")
        load.return_value[0]["value"] = 100
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            calculate_financial_answer("revenue growth 2025 2026")
        load.return_value = records(10**400)
        with self.assertRaisesRegex(ValueError, "Invalid value"):
            calculate_financial_answer("revenue 2026")

    def test_report_analysis_rejects_nonfinite_metrics(self):
        from financial_extraction_agent import extract_financial_data
        for year in (2025, 2026):
            current, previous = map(extract_financial_data, (2026, 2025))
            target = current if year == 2026 else previous
            target["financial_data"]["Total revenue"] = 1e-310
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                report.analyze_financial_data(current, previous)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.thread = config()
        self.enterContext(patch("microsoft_rag.rank_sentences", return_value=[EVIDENCE]))
        self.enterContext(patch("microsoft_rag.call_ollama_json", return_value={"sentence_ids": [1]}))
        self.summary = self.enterContext(patch("executive_summary_agent.call_ollama_json",
                                               return_value={"selected_ids": ["R1"]}))

    def start(self, year=2026):
        return report.graph.invoke({"fiscal_year": year}, self.thread)

    def resume(self, decision):
        return report.graph.invoke(Command(resume=decision), self.thread)

    def test_completed_to_failed(self):
        for decision in ("approve", "reject"):
            self.start()
            self.resume(decision)
            result = self.start(1900)
            self.assertEqual(result["status"], "failed")
            for key in ("analysis", "business_result", "report", "approval_status", "previous_data"):
                self.assertIsNone(result.get(key), key)

    def test_missing_year_never_inherited(self):
        self.start()
        self.resume("approve")
        result = report.graph.invoke({}, self.thread)
        self.assertEqual(result["error_category"], "invalid_year")
        self.assertIsNone(result.get("report"))

    def test_failed_to_success_and_repeated_success(self):
        self.assertEqual(self.start(1900)["status"], "failed")
        for count in (1, 2):
            draft = self.start()
            self.assertIsNone(draft.get("error"))
            self.assertIsNone(draft.get("error_category"))
            self.assertEqual(draft["approval_status"], "pending_review")
            self.assertEqual(self.resume("approve")["status"], "approved")
            self.assertEqual(self.summary.call_count, count)

    def test_pending_cannot_be_replaced(self):
        draft = self.start()
        with self.assertRaisesRegex(ValueError, "Approval pending"):
            self.start(1900)
        self.assertEqual(report.graph.get_state(self.thread).values["report"], draft["report"])
        self.assertEqual(self.resume("reject")["status"], "rejected")
        with self.assertRaisesRegex(ValueError, "pending approval"):
            self.resume("approve")

    def test_historical_checkpoint_cannot_replace_draft(self):
        self.start(1900)
        old = report.graph.get_state(self.thread).config
        self.start()
        with self.assertRaisesRegex(ValueError, "current report thread"):
            report.graph.invoke({"fiscal_year": 1900}, old)
        self.assertEqual(self.resume("approve")["status"], "approved")

    def test_invalid_decision(self):
        self.start()
        result = self.resume("perhaps")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_category"], "invalid_decision")
        self.assertEqual(result["report"]["approval_status"], "invalid")


class ErrorTests(unittest.TestCase):
    def test_interrupts_propagate(self):
        from langgraph.errors import GraphInterrupt
        with patch("financial_report_workflow.extract_financial_data", side_effect=GraphInterrupt()):
            with self.assertRaises(GraphInterrupt):
                report.extraction_node({"fiscal_year": 2026})

    @patch("langchain_router.chain")
    def test_empty_stream(self, chain):
        chain.invoke.side_effect = ValueError("No data received from Ollama stream.")
        result = assistant.graph.invoke({"question": "What was revenue in 2026?"})
        self.assertEqual(result["error_category"], "empty_response")


    @patch("langchain_router.chain")
    def test_programming_errors_propagate(self, chain):
        chain.invoke.side_effect = ValueError("internal error")
        with self.assertRaisesRegex(ValueError, "internal error"):
            route_with_langchain("revenue 2026")
        with patch("financial_report_workflow.extract_financial_data", side_effect=TypeError("bug")):
            with self.assertRaisesRegex(TypeError, "bug"):
                report.extraction_node({"fiscal_year": 2026})

    @patch("langgraph_assistant.route_with_langchain", side_effect=LLMResponseError("timeout", "PRIVATE"))
    def test_safe_diagnostics(self, route):
        with self.assertLogs("langgraph_assistant", level="WARNING") as logs:
            result = assistant.graph.invoke({"question": "What was revenue in 2026?"})
        self.assertEqual(result["error_category"], "timeout")
        self.assertNotIn("PRIVATE", str(result) + str(logs.output))

    @patch("microsoft_rag.rank_sentences", return_value=[EVIDENCE])
    @patch("microsoft_rag.call_ollama_json", side_effect=LLMResponseError("connection_error", "offline"))
    def test_service_category_across_graphs(self, model, search):
        answer = assistant.graph.invoke({"question": "What factors contributed to revenue growth?"})
        result = report.graph.invoke({"fiscal_year": 2026}, config())
        self.assertEqual(answer["status"], "llm_service_error")
        self.assertEqual(result["status"], "failed")
        for output in (answer, result):
            self.assertEqual(output["error_category"], "connection_error")
