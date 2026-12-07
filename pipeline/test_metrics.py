import unittest
from unittest.mock import patch

from .metrics import score_predictions, summarize


def row(dataset='iwslt2017', status='ok', ttft=0.2, latency=1.0, tpot=0.1):
    return {'dataset': dataset, 'status': status, 'latency_seconds': latency,
            'ttft_client_seconds': ttft if status == 'ok' else None,
            'approximate_tpot_seconds': tpot if status == 'ok' else None, 'prediction': 'p', 'reference': 'r'}


def fake_chrf(predictions, references):
    return {1: 40.0, 2: 60.0}[len(predictions)]


class ScoreTest(unittest.TestCase):
    selected = {'iwslt2017': [{}], 'wmt24pp': [{}, {}]}

    @patch('pipeline.metrics.chrf_score', side_effect=fake_chrf)
    def test_trial_chrf_is_the_mean_of_dataset_scores(self, _):
        rows = [row(), row('wmt24pp'), row('wmt24pp')]
        scores = score_predictions(self.selected, rows)
        self.assertEqual(scores['datasets']['iwslt2017']['chrfpp'], 40.0)
        self.assertEqual(scores['datasets']['wmt24pp']['chrfpp'], 60.0)
        self.assertEqual(scores['chrfpp'], 50.0)

    @patch('pipeline.metrics.chrf_score', side_effect=fake_chrf)
    def test_decode_rate_is_the_mean_of_dataset_medians(self, _):
        rows = [row(tpot=0.1), row('wmt24pp', tpot=0.05), row('wmt24pp', tpot=0.025)]
        scores = score_predictions(self.selected, rows)
        self.assertEqual(scores['datasets']['iwslt2017']['estimated_decode_tokens_per_second_median'], 10.0)
        self.assertEqual(scores['datasets']['wmt24pp']['estimated_decode_tokens_per_second_median'], 30.0)
        self.assertEqual(scores['estimated_decode_tokens_per_second'], 20.0)

    @patch('pipeline.metrics.chrf_score', side_effect=fake_chrf)
    def test_ttft_median_is_the_mean_of_dataset_medians(self, _):
        rows = [row(ttft=0.1), row('wmt24pp', ttft=0.2), row('wmt24pp', ttft=0.4)]
        self.assertEqual(score_predictions(self.selected, rows)['ttft_ms_median'], 200.0)

    @patch('pipeline.metrics.chrf_score', side_effect=fake_chrf)
    def test_no_trial_chrf_when_a_translation_failed(self, _):
        rows = [row(), row('wmt24pp'), row('wmt24pp', status='error')]
        scores = score_predictions(self.selected, rows)
        self.assertFalse(scores['complete'])
        self.assertIsNone(scores['chrfpp'])
        self.assertIsNone(scores['datasets']['wmt24pp']['chrfpp'])


class SummarizeTest(unittest.TestCase):
    def test_percentiles_use_successful_requests(self):
        result = summarize([row(ttft=0.1), row(ttft=0.3), row(status='error')])
        self.assertEqual(result['succeeded'], 2)
        self.assertEqual(result['ttft_seconds']['p50'], 0.2)


if __name__ == '__main__':
    unittest.main()
