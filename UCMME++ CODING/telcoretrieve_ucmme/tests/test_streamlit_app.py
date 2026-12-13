import unittest
from unittest.mock import Mock, patch

from streamlit_app import (
    DEFAULT_DENSE_MODEL,
    _build_pipeline,
    _openai_answerer,
    load_uploaded_documents,
)


class UploadedFile:
    def __init__(self, name, content):
        self.name = name
        self._content = content

    def getvalue(self):
        return self._content


class StreamlitUploadTests(unittest.TestCase):
    def test_loads_text_and_jsonl_with_unique_source_citations(self):
        files = [
            UploadedFile("network.md", b"TS 38.331 Release 18 defines radio access control."),
            UploadedFile(
                "records.jsonl",
                b'{"id":"standard","text":"3GPP defines the network interface."}\n',
            ),
        ]

        documents = load_uploaded_documents(files)

        self.assertEqual(len(documents), 2)
        self.assertEqual(
            {document.metadata["source"] for document in documents},
            {"network.md", "records.jsonl"},
        )
        self.assertEqual(len({document.id for document in documents}), 2)

    def test_uploaded_documents_run_through_retrieval_pipeline(self):
        documents = load_uploaded_documents([
            UploadedFile(
                "radio.md",
                b"TS 38.331 Release 18 defines radio access control procedures.",
            ),
        ])
        pipeline = _build_pipeline(
            documents,
            answerer=None,
            chunk_size=1200,
            chunk_overlap=160,
            confidence_threshold=0.7,
            query_expansion=True,
            use_controller=True,
            use_reranker=True,
            use_dense=False,
            dense_model=DEFAULT_DENSE_MODEL,
        )

        result = pipeline.query("What does TS 38.331 Release 18 define?")

        self.assertTrue(result.hits)
        self.assertEqual(result.hits[0].document.metadata["source"], "radio.md")
        self.assertIn("radio", result.hits[0].document.text)

    def test_pipeline_uses_selected_chunk_settings(self):
        documents = load_uploaded_documents([
            UploadedFile("long.txt", ("radio access data " * 20).encode("utf-8")),
        ])

        pipeline = _build_pipeline(
            documents,
            answerer=None,
            chunk_size=60,
            chunk_overlap=10,
            confidence_threshold=0.7,
            query_expansion=False,
            use_controller=False,
            use_reranker=False,
            use_dense=False,
            dense_model=DEFAULT_DENSE_MODEL,
        )

        self.assertGreater(len(pipeline.documents), 1)

    def test_openai_answerer_sends_grounded_prompt_and_returns_text(self):
        client = Mock()
        client.responses.create.return_value.output_text = "Supported answer [source]."

        with patch("streamlit_app.OpenAI", return_value=client) as openai:
            answerer = _openai_answerer("test-key", "gpt-test")
            answer = answerer("Question and retrieved evidence")

        openai.assert_called_once_with(api_key="test-key", max_retries=2, timeout=30.0)
        client.responses.create.assert_called_once_with(
            model="gpt-test",
            input="Question and retrieved evidence",
            max_output_tokens=600,
        )
        self.assertEqual(answer, "Supported answer [source].")

    def test_rejects_unsupported_file_types(self):
        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            load_uploaded_documents([UploadedFile("document.exe", b"not a document")])

    def test_rejects_duplicate_jsonl_record_ids(self):
        content = (
            b'{"id":"same","text":"first record"}\n'
            b'{"id":"same","text":"second record"}\n'
        )
        with self.assertRaisesRegex(ValueError, "make the JSONL record ids unique"):
            load_uploaded_documents([UploadedFile("records.jsonl", content)])

    def test_rejects_empty_uploads(self):
        with self.assertRaisesRegex(ValueError, "Upload at least one"):
            load_uploaded_documents([])


if __name__ == "__main__":
    unittest.main()
