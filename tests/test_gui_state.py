"""GUI snapshot format and interrupted-write regression checks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from GUIState import read_gui_state, write_gui_state


class GUIStateTests(unittest.TestCase):
    def test_round_trip_numpy_shapes_and_scalars(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'settings' / 'gui_state.json'
            state = {'cases': [{}, {}, {}, {'draft': {'payload_mass': '4000'}}], 'selected_case': 3, 'result': {
                'x': np.arange(12.).reshape(3, 4), 'angle': np.asarray(0.5),
                'mass': np.float64(12500), 'iterations': np.int64(24)}}
            write_gui_state(path, state)
            restored = read_gui_state(path)
            np.testing.assert_array_equal(restored['result']['x'], state['result']['x'])
            self.assertEqual(restored['result']['angle'].shape, ())
            self.assertEqual(restored['result']['mass'], 12500)
            self.assertEqual(restored['result']['iterations'], 24)
            self.assertEqual(restored['selected_case'], 3)
            self.assertEqual(restored['cases'][3]['draft']['payload_mass'], '4000')
            self.assertEqual(list(path.parent.glob('*.tmp')), [])

    def test_legacy_three_case_session_adds_empty_fourth_case(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'legacy.json'
            cases = [{'request': {'configuration': 1}, 'result': {'payload_mass': 12000.}},
                     {'draft': {'payload_mass': '5000'}}, {'visible': False}]
            write_gui_state(path, {'cases': cases, 'selected_case': 2})
            restored = read_gui_state(path)
            self.assertEqual(restored['cases'][:3], cases)
            self.assertEqual(restored['cases'][3], {})
            self.assertEqual(restored['selected_case'], 2)

    def test_failed_replace_keeps_previous_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gui_state.json'
            write_gui_state(path, {'cases': [{}, {}, {}], 'selected_case': 1})
            before = path.read_bytes()
            with patch('GUIState.os.replace', side_effect=OSError('disk unavailable')):
                with self.assertRaises(OSError):
                    write_gui_state(path, {'cases': [{}, {}, {}], 'selected_case': 2})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(path.parent.glob('*.tmp')), [])

    def test_rejects_invalid_or_unknown_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gui_state.json'
            for text in ('{broken', '[]', '{"version":999,"cases":[{},{},{}]}',
                         '{"version":1,"cases":[]}'):
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaises(ValueError):
                        read_gui_state(path)
