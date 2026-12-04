"""Offline tests: meaningful guards without spending API credits."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock
from src.pdf import split_text
from src.chat import answer_question, FALLBACK, GroundedAnswer
from ingest import generate_pairs, QABatch, QAPair


def service():
    services = Mock()
    services.settings = NS(top_k=6, namespace='test', min_similarity=0.25,
                           embedding_model='test', chat_model='test')
    services.embed.return_value = [[0.1, 0.2]]
    return services


class PipelineTests(unittest.TestCase):
    def test_chunking_preserves_content_and_overlap(self):
        text = 'abcdefghijklmnopqrstuvwxyz'
        chunks = split_text(text, size=10, overlap=2)
        restored = chunks[0] + ''.join(c[2:] for c in chunks[1:])
        self.assertEqual(restored, text)
        self.assertEqual(split_text('   '), [])
        with self.assertRaises(ValueError):
            split_text(text, 10, 10)

    def test_no_matches_never_calls_chat(self):
        services = service()
        services.search.return_value = []
        self.assertEqual(answer_question(services, 'weather?'), (FALLBACK, []))
        services.chat.chat.completions.parse.assert_not_called()

    def test_low_similarity_never_calls_chat(self):
        services = service()
        services.search.return_value = [NS(score=0.1, metadata={})]
        self.assertEqual(answer_question(services, 'weather?'), (FALLBACK, []))
        services.chat.chat.completions.parse.assert_not_called()

    def test_invalid_citations_are_rejected(self):
        services = service()
        services.search.return_value = [NS(
            score=0.9, metadata={'source': 'a.pdf', 'page': 1, 'text': 'Leave is 20 days.'})]
        services.chat.chat.completions.parse.return_value = NS(choices=[NS(message=NS(
            parsed=GroundedAnswer(supported=True, answer='42 days', source_ids=[99])))])
        self.assertEqual(answer_question(services, 'leave?'), (FALLBACK, []))

    def test_fabricated_qa_evidence_is_rejected(self):
        services = service()
        services.chat.chat.completions.parse.return_value = NS(choices=[NS(message=NS(
            parsed=QABatch(pairs=[QAPair(question='Leave?', answer='42 days', evidence='42 days')])) )])
        with self.assertRaises(ValueError):
            generate_pairs(services, 'Leave is 20 days.')

    def test_supported_answer_keeps_source_page(self):
        services = service()
        services.search.return_value = [NS(
            score=0.9, metadata={'source': 'a.pdf', 'page': 2, 'text': 'Leave is 20 days.'})]
        services.chat.chat.completions.parse.return_value = NS(choices=[NS(message=NS(
            parsed=GroundedAnswer(supported=True, answer='20 days [1]', source_ids=[1])))])
        answer, sources = answer_question(services, 'leave?')
        self.assertEqual(answer, '20 days [1]')
        self.assertEqual(sources[0]['page'], 2)


if __name__ == '__main__':
    unittest.main()
