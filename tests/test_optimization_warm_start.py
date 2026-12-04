"""Reuse successful trajectories without accepting incompatible or broken snapshots."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from OptimizationGUI import (ComparisonCase, OptimizationApp, RECOVERY, nominal_request,
                             run_optimization, warm_start_compatible, worker)
from LV_Optimization_Type import LV_Optimization, _complete_initial_solution
from LV_Type_scaled import DispesrionFactorsType


class WarmStartTests(unittest.TestCase):
    def setUp(self):
        self.request = nominal_request(asdict(DispesrionFactorsType()), recovery='ASDS')
        self.previous = deepcopy(self.request)
        self.solution = {'success': True}

    def test_nearby_dispersion_edits_reuse_successful_result(self):
        self.request['dispersion']['BoosterStageCx0'] = .9
        self.assertTrue(warm_start_compatible(self.request, self.previous, self.solution))
        self.assertFalse(warm_start_compatible(self.request, self.previous, {'success': False}))
        self.assertFalse(warm_start_compatible(self.request, None, self.solution))
        self.request['dispersion']['BoosterStageCx0'] = .5
        self.assertFalse(warm_start_compatible(self.request, self.previous, self.solution))

    def test_changed_vehicle_recovery_site_or_target_requires_a_new_seed(self):
        changes = [dict(configuration=2), dict(recovery='RTLS'), dict(payload_mass_predefined=10000),
                   dict(launch_site=dict(self.request['launch_site'], altitude=100)),
                   dict(target_orbit=dict(self.request['target_orbit'], i=.7))]
        for change in changes:
            with self.subTest(change=change):
                self.assertFalse(warm_start_compatible(dict(self.request, **change), self.previous, self.solution))

    def test_builtin_guess_tries_every_seed_and_resolves_best_with_sensitivities(self):
        from DispersionFit import MULTISTART_SEEDS
        payloads = dict(zip(MULTISTART_SEEDS, (100., 300., 200., 50.)))
        calls = []
        def solve(*args, **kwargs):
            guess = kwargs['init_guess']
            calls.append((guess, kwargs['compute_sensitivities']))
            if isinstance(guess, dict):
                return dict(guess, sensitivity_derivatives={})
            payload = payloads.get(guess, 1.)
            return dict(success=True, payload_mass=payload, objective=-payload, seed=guess)
        with patch('LV_Optimization_Type.LV_Optimization') as constructor:
            constructor.return_value.SolveOptimiztion.side_effect = solve
            result = run_optimization(self.request, None)
        self.assertEqual(calls[:-1], [(seed, False) for seed in MULTISTART_SEEDS])
        self.assertEqual((calls[-1][0]['seed'], calls[-1][1]), (.5, True))
        self.assertEqual(result['payload_mass'], 300.)
        self.assertIn('sensitivity_derivatives', result)
        self.assertEqual(result['multistart']['objective_spread'], 250.)
        with patch('LV_Optimization_Type.LV_Optimization') as constructor:
            constructor.return_value.SolveOptimiztion.side_effect = solve
            calls.clear()
            run_optimization(self.request, None, seeds=())
        self.assertEqual(calls, [(None, True)])

    def test_solver_and_worker_receive_private_snapshot(self):
        self.request['dispersion']['BoosterStageCx0'] = .95
        with patch('LV_Optimization_Type.LV_Optimization') as constructor:
            run_optimization(self.request, None, initial_solution=self.solution)
        self.assertIs(constructor.return_value.SolveOptimiztion.call_args.kwargs['init_guess'], self.solution)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / 'inputs.json').write_text(json.dumps(self.request))
            (path / 'initial_request.json').write_text(json.dumps(self.previous))
            with (path / 'initial_solution.pickle').open('wb') as stream:
                pickle.dump(self.solution, stream)
            with patch('OptimizationGUI.run_optimization', return_value={'success': True}) as solve:
                worker(path)
            self.assertEqual(solve.call_args.kwargs['initial_solution'], self.solution)
            self.previous['recovery'] = 'RTLS'
            (path / 'initial_request.json').write_text(json.dumps(self.previous))
            with patch('OptimizationGUI.run_optimization', return_value={'success': True}) as solve:
                worker(path)
            self.assertIsNone(solve.call_args.kwargs['initial_solution'])

    def test_gui_can_run_builtin_guess_without_discarding_case_results(self):
        for builtin in (False, True):
            with self.subTest(builtin=builtin), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                selected = ComparisonCase('Case 2', 'red', request=self.previous, result=self.solution)
                other = ComparisonCase('Case 3', 'blue', result={'success': True, 'payload_mass': 123.})
                app = Mock()
                app.process = None
                app.selected_case = 0
                app.cases = [selected, other]
                app.variables = {}
                app.orbit_variables = {}
                app.vehicles = {'test': 1}
                app.vehicle.get.return_value = 'test'
                app.recovery.get.return_value = next(key for key, value in RECOVERY.items() if value == 'ASDS')
                app.capture_inputs.return_value = {'launch_site': self.request['launch_site']}
                app._new_job_directory.return_value = path
                with patch('OptimizationGUI.nominal_request', return_value=self.request), \
                     patch('OptimizationGUI.subprocess.Popen'):
                    OptimizationApp.run(app, use_builtin_guess=builtin)
                self.addCleanup(app.log_stream.close)
                self.assertEqual((path / 'initial_solution.pickle').exists(), not builtin)
                self.assertEqual((path / 'initial_request.json').exists(), not builtin)
                self.assertIs(selected.result, self.solution)
                self.assertEqual(other.result['payload_mass'], 123.)
                with patch('OptimizationGUI.run_optimization', return_value={'success': True}) as solve:
                    worker(path)
                self.assertEqual(solve.call_args.kwargs['initial_solution'], None if builtin else self.solution)
                self.assertIn('built-in initial guess' if builtin else 'previous successful trajectory',
                              app.append_log.call_args.args[0])

    def test_mesh_and_finite_values_are_checked_at_the_solver_boundary(self):
        model = LV_Optimization(DispesrionFactorsType())
        solution = {name: 1. for name in ('payload_mass', 'dt1', 'dt2', 'dt3', 'LaunchAz')}
        for suffix, phase, count in (('1', model.booster, model.booster.N),
                                      ('2', model.eci, model.eci.N[0]),
                                      ('3', model.eci, model.eci.N[1])):
            solution['x' + suffix] = np.zeros((phase.nx, count + 1))
            solution['u' + suffix] = np.zeros((phase.nu, count))
        self.assertTrue(_complete_initial_solution(model, solution, 'EXP'))
        self.assertFalse(_complete_initial_solution(model, solution, 'ASDS'))
        for values in (np.zeros((model.booster.nx, 3)), np.full_like(solution['x1'], np.nan)):
            self.assertFalse(_complete_initial_solution(model, dict(solution, x1=values), 'EXP'))
        self.assertFalse(_complete_initial_solution(model, dict(solution, dt1=-1), 'EXP'))
