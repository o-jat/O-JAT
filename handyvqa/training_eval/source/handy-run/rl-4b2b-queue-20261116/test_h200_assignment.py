import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import dispatch


class H200AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.deployment = {'models': {'4b-rl': 'four', '2b-rl': 'two'}, 'questions_per_model': 503}

    def test_model_scope_overrides_global_coverage_and_other_priority(self):
        with patch.object(dispatch, 'completed_counts', return_value={'4b-rl': 0, '2b-rl': 500}):
            self.assertEqual(dispatch.model_order(self.deployment,
                priority=['4b-rl', '2b-rl'], allowed=['2b-rl']), ['2b-rl'])

    def test_finished_assignment_never_falls_back_to_other_model(self):
        with patch.object(dispatch, 'completed_counts', return_value={'4b-rl': 0, '2b-rl': 503}):
            self.assertEqual(dispatch.model_order(self.deployment, allowed=['2b-rl']), [])

    def test_invalid_scope_rejected(self):
        with patch.object(dispatch, 'completed_counts', return_value={'4b-rl': 0, '2b-rl': 0}):
            for allowed in [[], ['unknown'], ['2b-rl', '2b-rl']]:
                with self.assertRaises(ValueError):dispatch.model_order(self.deployment, allowed=allowed)


if __name__ == '__main__':unittest.main()
