"""GUI integration checks; display checks skip on headless machines."""
from dataclasses import asdict
from copy import deepcopy
from contextlib import ExitStack
import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("MPLBACKEND", "Agg")

import casadi as ca
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from IntegratedResults import draw_integrated_results, second_stage_coast, return_controls
from Trajectory3D import second_burn_history
from VehicleDefinitions import BUILTIN_VEHICLES

from OptimizationGUI import (
    DispesrionFactorsType, OptimizationApp, draw_phase, nominal_request,
    parse_dispersion, parse_target_orbit, run_optimization, worker,
    orbital_diagnostics, thrust_velocity_angle, second_stage_propellant_remaining, launch_azimuth_text,
    default_case_inputs, RECOVERY, VEHICLES, VLType, stage_two_speed_acceleration, ComparisonCase,
)


class CaseSettingsImportTests(unittest.TestCase):
    def make_app(self):
        app = OptimizationApp.__new__(OptimizationApp)
        app.process, app.selected_case, app.loading_case = None, 0, False
        app.cases = [ComparisonCase(f'Case {i + 1}', color) for i, color in enumerate(('blue', 'red', 'green', 'orange'))]
        app.capture_inputs = Mock(side_effect=lambda: deepcopy(app.cases[app.selected_case].draft))
        app.load_case_form, app.status = Mock(), Mock()
        return app

    def test_import_uses_last_run_inputs_preserves_results_and_copies_independently(self):
        app = self.make_app()
        source, target = app.cases[:2]
        source.computed_inputs = default_case_inputs()
        source.computed_inputs.update(payload_mass='12000', recovery='ASDS — Drone ship')
        source.computed_inputs['orbit']['apogee'] = '420'
        source.computed_inputs['dispersion']['FirstStageThrust'] = '1.025'
        source.computed_inputs['launch_site']['latitude'] = '30.0'
        source.draft['payload_mass'] = '9999'  # Edits made after the run.
        source.result, target.result = {'payload_mass': 12000}, {'payload_mass': 5000}
        target.computed_inputs, target.request = default_case_inputs(), {'configuration': 1}
        previous_result, previous_request = target.result, target.request
        app.import_case_settings(1, 0)
        self.assertEqual(target.draft, source.computed_inputs)
        self.assertEqual(source.draft['payload_mass'], '9999')
        self.assertIs(target.result, previous_result)
        self.assertIs(target.request, previous_request)
        self.assertEqual(target.name, 'Case 2')
        self.assertEqual(target.color, 'red')
        self.assertTrue(target.edited)
        target.draft['orbit']['apogee'] = '500'
        target.draft['dispersion']['FirstStageThrust'] = '1.1'
        self.assertEqual(source.computed_inputs['orbit']['apogee'], '420')
        self.assertEqual(source.computed_inputs['dispersion']['FirstStageThrust'], '1.025')
        app.load_case_form.assert_called_once_with(1)
        self.assertIn('last-run settings', app.status.set.call_args.args[0])

    def test_import_unrun_case_captures_current_form_and_blocks_during_run(self):
        app = self.make_app()
        latest = default_case_inputs()
        latest['payload_mass'] = '7000'
        app.capture_inputs.return_value = latest
        app.capture_inputs.side_effect = None
        app.import_case_settings(2, 0)
        self.assertEqual(app.cases[2].draft, latest)
        self.assertIsNot(app.cases[2].draft, app.cases[0].draft)
        self.assertIn('current settings', app.status.set.call_args.args[0])
        app.process = Mock()
        app.load_case_form.reset_mock()
        app.import_case_settings(1, 0)
        app.load_case_form.assert_not_called()

    def test_fourth_case_imports_and_supplies_settings(self):
        app = self.make_app()
        app.cases[0].computed_inputs = default_case_inputs()
        app.cases[0].computed_inputs['payload_mass'] = '4000'
        app.import_case_settings(3, 0)
        self.assertEqual(app.cases[3].draft['payload_mass'], '4000')
        app.cases[3].computed_inputs = deepcopy(app.cases[3].draft)
        app.import_case_settings(1, 3)
        self.assertEqual(app.cases[1].draft['payload_mass'], '4000')
        self.assertIsNot(app.cases[1].draft, app.cases[3].computed_inputs)

    def test_import_restores_custom_vehicle_snapshot(self):
        app = self.make_app()
        source = app.cases[0]
        source.computed_inputs = default_case_inputs()
        original = {'name': 'Custom rocket', 'parameters': {'SecondStage_Thrust': 123.}}
        source.computed_inputs.update(vehicle='Custom rocket', vehicle_definition=deepcopy(original))
        restored = dict(original, name='Custom rocket (2)')
        app.vehicles = {'Custom rocket (2)': restored}
        app.import_vehicle = Mock(return_value='Custom rocket (2)')
        app.import_case_settings(1, 0)
        app.import_vehicle.assert_called_once_with(original)
        self.assertEqual(app.cases[1].draft['vehicle'], 'Custom rocket (2)')
        self.assertEqual(app.cases[1].draft['vehicle_definition'], restored)
        self.assertEqual(source.computed_inputs['vehicle_definition'], original)
        self.assertFalse(app.loading_case)

    def test_menu_excludes_target_and_imports_chosen_source(self):
        app = self.make_app()
        app.cases[0].computed_inputs = default_case_inputs()
        app.import_case_settings = Mock()
        menu = Mock()
        app.populate_case_import_menu(menu, 1)
        commands = menu.add_command.call_args_list
        self.assertEqual([call.kwargs['label'] for call in commands],
                         ['From Case 1 · last-run settings', 'From Case 3 · current settings',
                          'From Case 4 · current settings'])
        commands[0].kwargs['command']()
        app.import_case_settings.assert_called_once_with(1, 0)


class DispersionFormTests(unittest.TestCase):
    def test_numbered_booster_telemetry_remains_visible_beyond_simulation_end(self):
        from TelemetryCSV import TelemetryData, make_plot_axes
        time = np.arange(11.)
        booster = {'altitude': np.where(time >= 5, (10-time)/10, np.nan),
                   'speed': np.where(time >= 5, 10-time, np.nan)}
        for mode in ('Phase columns', 'Stage 1 / booster', 'Booster'):
            with self.subTest(mode=mode):
                explicit = mode == 'Phase columns'
                data = TelemetryData(Path('flight.csv'), time,
                                     {'primary': {} if explicit else booster,
                                      'stage1': {}, 'stage2': {},
                                      'booster': booster if explicit else {}}, 'test')
                app = OptimizationApp.__new__(OptimizationApp)
                result = {'x4': np.zeros((2, 5)), 't4_vec': np.array([5., 7.]), 'payload_mass': 10000.}
                case = Mock(result=result, request=nominal_request(asdict(DispesrionFactorsType())), color='blue')
                case.name = 'Case 1'
                app.cases = [case]
                app.case_visible = [Mock(get=Mock(return_value=True))]
                app.telemetry = data
                app.telemetry_visible = Mock(get=Mock(return_value=True))
                app.telemetry_primary = Mock(get=Mock(return_value=mode))
                app.telemetry_shift = -1.
                app.telemetry_color = '#CC79A7'
                app.telemetry_info, app.summary, app.notebook = Mock(), Mock(), Mock()
                app.tabs = {'Booster': Mock(), 'Booster 2': Mock(), 'First stage': Mock()}
                app.figures = {'Booster': Figure()}
                app.canvases = {'Booster': Mock()}
                app.update_case_labels, app.schedule_save = Mock(), Mock()
                app.render_sensitivity_report = Mock()
                def draw(figure, phase, *args, **kwargs):
                    make_plot_axes(figure, phase)
                with patch('OptimizationGUI.draw_phase', side_effect=draw), \
                     patch('OptimizationGUI.remaining_propellant_text', return_value='—'):
                    app.refresh_comparison()
                for axis_index in (1, 2, 5, 6):  # Altitude, speed, derived pressure/heating.
                    line = app.figures['Booster'].axes[axis_index].lines[0]
                    valid = np.isfinite(line.get_ydata())
                    last_time = line.get_xdata()[valid][-1]
                    self.assertEqual(last_time, 7. if mode == 'Stage 1 / booster' else 9.)
                self.assertEqual(np.isfinite(app.telemetry.channels('booster', mode)['speed']).sum(), 6)

    def test_load_numbered_csv_selects_phase_columns_and_legacy_csv_selects_primary(self):
        import tkinter as tk
        interpreter = tk.Tcl()
        app = OptimizationApp.__new__(OptimizationApp)
        app.root = Mock()
        app.telemetry_primary = tk.StringVar(master=interpreter, value='Stage 2')
        app.telemetry_shift_input = tk.StringVar(master=interpreter, value='10')
        app.telemetry_visible = tk.BooleanVar(master=interpreter, value=False)
        app.telemetry_color = '#CC79A7'
        app.cases = [Mock(color='blue'), Mock(color='red'), Mock(color='green')]
        app.refresh_comparison = Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'flight.csv'
            path.write_text('time_s,velocity1_kmh,altitude1_km,acceleration1_g,'
                            'velocity2_kmh,altitude2_km,velocity3_kmh,altitude3_km\n'
                            '0,36,1,1,,,,\n1,,,,72,2,18,1\n')
            with patch('tkinter.filedialog.askopenfilename', return_value=str(path)), \
                 patch('tkinter.messagebox.showerror') as error:
                app.load_telemetry()
                error.assert_not_called()
            self.assertEqual(app.telemetry_primary.get(), 'Phase columns')
            self.assertEqual(app.telemetry.groups['primary'], {})
            self.assertEqual(app.telemetry.groups['booster']['speed'][1], 5.)
            self.assertTrue(app.telemetry_visible.get())
            self.assertEqual(app.telemetry_shift, 0.)
            app.refresh_comparison.assert_called_once()
            # Reopening a numbered file also replaces an old saved assignment.
            app.telemetry_primary.set('Stage 1 / booster')
            app.select_telemetry_column_mode()
            self.assertEqual(app.telemetry_primary.get(), 'Phase columns')
            path.write_text('time_s,speed_kmh,altitude_km\n0,36,1\n1,72,2\n')
            with patch('tkinter.filedialog.askopenfilename', return_value=str(path)):
                app.load_telemetry()
            self.assertEqual(app.telemetry_primary.get(), 'Stage 1 / booster')

    def test_fit_dialog_exposes_saves_and_submits_new_scales_without_a_display(self):
        import tkinter as tk
        from tkinter import ttk
        from DispersionFit import ERROR_SCALES
        interpreter = tk.Tcl()
        string_var, boolean_var = tk.StringVar, tk.BooleanVar
        for saved in ({}, {'acceleration_scale': '2.5', 'pressure_scale': '8', 'phase_time_scale': '3', 'loss': 'squared'},
                      {'fit_mode': 'vehicle'}):
            with self.subTest(saved=saved), ExitStack() as stack:
                stack.enter_context(patch.object(tk, 'Toplevel'))
                stack.enter_context(patch.object(tk, 'Canvas'))
                stack.enter_context(patch.object(tk, 'StringVar',
                    side_effect=lambda **kwargs: string_var(master=interpreter, **kwargs)))
                stack.enter_context(patch.object(tk, 'BooleanVar',
                    side_effect=lambda **kwargs: boolean_var(master=interpreter, **kwargs)))
                labels = stack.enter_context(patch.object(ttk, 'Label'))
                entries = stack.enter_context(patch.object(ttk, 'Entry'))
                buttons = stack.enter_context(patch.object(ttk, 'Button'))
                combos = stack.enter_context(patch.object(ttk, 'Combobox'))
                for name in ('Frame', 'Checkbutton', 'Scrollbar'):
                    stack.enter_context(patch.object(ttk, name))
                app = OptimizationApp.__new__(OptimizationApp)
                app.process, app.telemetry, app.root = None, Mock(), Mock()
                app.selected_case = 0
                app.cases = [Mock(name='case', fit_settings=deepcopy(saved), result=None)]
                app.cases[0].name = 'Case 1'
                app.form_request = Mock(return_value=nominal_request(asdict(DispesrionFactorsType())))
                app.schedule_save, app.start_fit = Mock(), Mock()
                app.open_fit_dialog()
                label_text = {call.kwargs.get('text') for call in labels.call_args_list}
                self.assertIn('Acceleration error scale [m/s²]', label_text)
                self.assertIn('Dynamic pressure error scale [kPa]', label_text)
                self.assertIn('Phase timing error scale [s]', label_text)
                # Parameter entries precede settings; find the settings variables
                # by their order, shared with the dialog's named settings.
                settings = [call.kwargs['textvariable'] for call in entries.call_args_list[-(len(ERROR_SCALES)+2):]]
                fields = dict(zip(('max_evaluations', *ERROR_SCALES, 'regularization'), settings))
                for key in ('acceleration_scale', 'pressure_scale', 'phase_time_scale'):
                    self.assertEqual(float(fields[key].get()), float(saved.get(key, ERROR_SCALES[key])))
                loss = combos.call_args_list[0].kwargs['textvariable']
                self.assertEqual(loss.get(), saved.get('loss', 'robust'))
                loss.set('squared')
                self.assertEqual(app.cases[0].fit_settings['loss'], 'squared')
                fields['acceleration_scale'].set('3.5')
                fields['pressure_scale'].set('7.5')
                fields['phase_time_scale'].set('4')
                self.assertEqual(app.cases[0].fit_settings['acceleration_scale'], '3.5')
                self.assertEqual(app.cases[0].fit_settings['pressure_scale'], '7.5')
                self.assertEqual(app.cases[0].fit_settings['phase_time_scale'], '4')
                start = next(call.kwargs['command'] for call in buttons.call_args_list
                             if call.kwargs['text'] == 'Start search')
                start()
                options, target = app.start_fit.call_args.args
                self.assertEqual(options['fit_mode'], saved.get('fit_mode', 'dispersion'))
                if options['fit_mode'] == 'vehicle':
                    self.assertIn('FirstStage_SL_Thrust', options['parameters'])
                    self.assertIn('Booster_MaxDynamicPressure', options['parameters'])
                    self.assertAlmostEqual(options['bounds']['FirstStage_SL_Thrust'][0], .8 * VLType().FirstStage_SL_Thrust)
                self.assertEqual(options['loss'], 'squared')
                self.assertEqual(options['acceleration_scale'], 3.5)
                self.assertEqual(options['pressure_scale'], 7.5)
                self.assertEqual(options['phase_time_scale'], 4.)
                self.assertEqual(target, 0)

    def test_start_fit_rejects_invalid_new_scales_without_starting_a_worker(self):
        from DispersionFit import ERROR_SCALES
        app = OptimizationApp.__new__(OptimizationApp)
        app.process, app.telemetry = None, Mock()
        app.form_request = Mock(return_value=nominal_request(asdict(DispesrionFactorsType())))
        options = dict(ERROR_SCALES, parameters=['FirstStageThrust'], max_evaluations=3,
                       bounds={'FirstStageThrust': (.9, 1.1)}, regularization=.01)
        with patch('OptimizationGUI.subprocess.Popen') as worker_process:
            for key in ('acceleration_scale', 'pressure_scale', 'phase_time_scale'):
                for value in (0., -1., np.nan, np.inf):
                    with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, 'Error scales'):
                        app.start_fit(dict(options, **{key: value}), 0)
            worker_process.assert_not_called()

    def test_fit_report_displays_phase_duration_and_overrun_without_a_display(self):
        app = OptimizationApp.__new__(OptimizationApp)
        timing = dict(telemetry_duration=100., simulation_duration=110., duration_error=10.,
                      late_samples=10, end_overrun=10., penalty=3.)
        baseline = dict(score=4., request={'payload_mass_predefined': 10000., 'dispersion': {}},
                        synchronization={'phase': 'stage1', 'shift': 7.}, errors={},
                        phase_timing={'stage1': timing})
        best = deepcopy(baseline)
        best['phase_timing']['stage1'].update(simulation_duration=100., duration_error=0.,
                                             late_samples=0, end_overrun=0., penalty=0.)
        report = dict(baseline=baseline, best=best, termination='done', evaluations=3,
                      parameters=[], settings={'phase_time_scale': 5.})
        app.selected_case = 0
        app.cases = [Mock(fit_report=report)]
        app.cases[0].name = 'Case 1'
        app.fit_report_view = Mock()
        app.render_fit_report()
        text = app.fit_report_view.insert.call_args.args[1]
        self.assertIn('Phase timing: 5 s', text)
        self.assertIn('telemetry 100 s; simulation 110 → 100 s (difference +0 s)', text)
        self.assertIn('0 late samples; end overrun 0 s; timing penalty 0', text)

    def test_defaults_and_fractional_edits(self):
        defaults = asdict(DispesrionFactorsType())
        self.assertEqual(asdict(parse_dispersion(defaults)), defaults)
        edits = {name: str(value) for name, value in defaults.items()}
        edits.update(FirstStageThrust="1.025", FirstStage_EmptyMass="-150.5")
        parsed = parse_dispersion(edits)
        self.assertEqual(parsed.FirstStageThrust, 1.025)
        self.assertEqual(parsed.FirstStage_EmptyMass, -150.5)

    def test_rejects_invalid_values_before_solving(self):
        for name, value in (("FirstStageIsp", ""), ("SecondStageIsp", "NaN"),
                            ("LaunchAltDelta", "inf"), ("FirstStageThrust", "0"),
                            ("AtmosphereDensity", "-1"), ("StagePartitionDelta", "0.99"),
                            ("FirstStage_EmptyMass", "-10000000"),
                            ("SecondStage_PropMass", "-10000000")):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                parse_dispersion(dict(asdict(DispesrionFactorsType()), **{name: value}))

    def test_starship_v3_configuration(self):
        self.assertEqual(VEHICLES["Starship V3"], 3)
        request = nominal_request(asdict(DispesrionFactorsType()), configuration=3)
        self.assertEqual(request["configuration"], 3)
        model = VLType()
        model.ApplyVehicleConfiguration(3)
        self.assertEqual(model.FirstStagePropellentMass, 3650e3)
        self.assertEqual(model.SecondStagePropellentMass, 1600e3)
        self.assertAlmostEqual(model.FirstStage_SL_Thrust, 8240e3 * 9.80665)
        self.assertAlmostEqual(model.SecondStage_Thrust, 1614e3 * 9.80665)
        with self.assertRaisesRegex(ValueError, "Unknown launch vehicle configuration"):
            model.ApplyVehicleConfiguration(99)

    def test_solver_receives_snapshot_and_nominal_target(self):
        request = nominal_request(asdict(DispesrionFactorsType(FirstStageThrust=1.02)), 2, "RTLS")
        with patch("LV_Optimization_Type.LV_Optimization") as constructor:
            run_optimization(request, None)
        self.assertEqual(constructor.call_args.args[0].FirstStageThrust, 1.02)
        self.assertEqual(constructor.call_args.args[1], 2)
        arguments = constructor.return_value.SolveOptimiztion.call_args.kwargs
        self.assertEqual(arguments["RecoveryStrategy"], "RTLS")
        self.assertEqual(arguments["Target_Orbit"]["apogee"], 6578137.0)
        self.assertEqual(arguments["payload_mass_predefined"], -1)
        self.assertFalse(arguments["Plot_interm"])

    def test_custom_orbit_units_and_solver_handoff(self):
        request = nominal_request(asdict(DispesrionFactorsType()), orbit_values={
            "apogee": "35786", "perigee": "200", "inclination": "51.6"})
        target = request["target_orbit"]
        self.assertEqual(target["apogee"], 42164137.0)
        self.assertEqual(target["perigee"], 6578137.0)
        self.assertAlmostEqual(target["i"], np.deg2rad(51.6))
        with patch("LV_Optimization_Type.LV_Optimization") as constructor:
            run_optimization(request, None)
        self.assertEqual(constructor.return_value.SolveOptimiztion.call_args.kwargs["Target_Orbit"], target)

    def test_invalid_orbits_are_rejected(self):
        defaults = {"apogee": "200", "perigee": "200", "inclination": "28.6"}
        for name, value in (("apogee", ""), ("perigee", "NaN"),
                            ("inclination", "inf"), ("perigee", "0"),
                            ("apogee", "-1"), ("apogee", "199"),
                            ("inclination", "-0.1"), ("inclination", "180.1"),
                            ("apogee", "1e308")):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                parse_target_orbit(dict(defaults, **{name: value}))

    def test_payload_mass_forwarding_and_maximize_mode(self):
        for value in ("12500.5", "0", "-1"):
            with self.subTest(value=value):
                request = nominal_request(asdict(DispesrionFactorsType()), payload_mass=value)
                self.assertEqual(request["payload_mass_predefined"], float(value))
                with patch("LV_Optimization_Type.LV_Optimization") as constructor:
                    run_optimization(request, None)
                self.assertEqual(constructor.return_value.SolveOptimiztion.call_args.kwargs[
                    "payload_mass_predefined"], float(value))

    def test_invalid_payload_mass_is_rejected(self):
        for value in ("", "abc", "NaN", "inf", "-inf"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Payload mass"):
                nominal_request(asdict(DispesrionFactorsType()), payload_mass=value)

    def test_worker_persists_failure_separately(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "inputs.json").write_text(json.dumps(nominal_request(asdict(DispesrionFactorsType()))))
            with patch("OptimizationGUI.run_optimization", return_value={"success": False}):
                worker(directory)
            self.assertTrue((directory / "solution_Failed.pickle").exists())
            self.assertFalse((directory / "solution.pickle").exists())


class RemainingPropellantTests(unittest.TestCase):
    def test_azimuth_display_uses_saved_launchaz_in_degrees(self):
        self.assertEqual(launch_azimuth_text({'LaunchAz': np.array(np.deg2rad(-43.2))}), '-43.20°')
        self.assertEqual(launch_azimuth_text({'LaunchAz': np.array([np.deg2rad(80.)])}), '80.00°')
        self.assertEqual(launch_azimuth_text({}), 'unavailable')

    def test_payload_separation_subtracts_dispersed_dry_mass_and_final_burn(self):
        for configuration, dry, first_prop, second_prop in ((1, 4000, 395700, 92670),
                                                            (2, 85000, 3250000, 1500000),
                                                            (3, 85000, 3650000, 1600000)):
            with self.subTest(configuration=configuration):
                partition_delta, dry_offset = 0.02, 500
                expected_dry = dry * (1 - partition_delta * (first_prop + second_prop) / second_prop) + dry_offset
                state = np.zeros((7, 2))
                state[6, -1] = expected_dry + 12500 + 800 + 1234.5
                result = {'configuration': configuration,
                          'dispersion': asdict(DispesrionFactorsType(StagePartitionDelta=partition_delta,
                                                                    SecondStage_EmptyMass=dry_offset)),
                          'x3': state, 'payload_mass': 12500, 'propellant_mass_for_final_dv': 800}
                self.assertAlmostEqual(second_stage_propellant_remaining(result), 1234.5)
                # Draft or unrelated request settings cannot override saved metadata.
                self.assertAlmostEqual(second_stage_propellant_remaining(result, {'configuration': 1, 'dispersion': {}}), 1234.5)

    def test_missing_final_burn_is_not_reported_as_zero(self):
        self.assertIsNone(second_stage_propellant_remaining({}))


class DiagnosticTests(unittest.TestCase):
    def test_circular_orbit_and_outbound_radial_motion(self):
        mu, radius = 3.986004418e14, 7000000.0
        speed = np.sqrt(mu / radius)
        state = np.array([[radius, radius], [0, 0], [0, 0],
                          [0, 100], [speed, speed], [0, 0], [10000, 10000]])
        result = orbital_diagnostics(state)
        np.testing.assert_allclose(result["radius"], radius)
        np.testing.assert_allclose(result["radial"], [0, 100])
        np.testing.assert_allclose(result["transverse"], speed)
        self.assertAlmostEqual(result["eccentricity"][0], 0)
        self.assertAlmostEqual(result["energy"][0], -mu / (2 * radius))
        self.assertAlmostEqual(result["energy"][1] - result["energy"][0], 5000)
        np.testing.assert_allclose(result["flight_path"], [0, np.rad2deg(np.arctan2(100, speed))])

    def test_thrust_angle_is_independent_of_throttle_and_handles_zero_thrust(self):
        state = np.zeros((7, 5))
        state[3] = 100
        control = np.array([[100, 50, 0, 0], [0, 0, 50, 0], [0, 0, 0, 0]])
        angles = thrust_velocity_angle(state, control)
        np.testing.assert_allclose(angles[:3], [0, 0, 90])
        self.assertTrue(np.isnan(angles[3]))
        state[3:6] = 0
        state[0] = 7000000
        self.assertTrue(np.all(np.isnan(orbital_diagnostics(state)["flight_path"])))


class SimulationAccelerationTests(unittest.TestCase):
    def test_gravity_only_speed_change_is_signed_not_specific_acceleration(self):
        # Radial ballistic ascent in a constant-g test trajectory, with no thrust.
        time = np.array([0., 1., 3.])
        state = np.zeros((7, 3))
        state[0] = 6378137 + 100*time - 0.5*9.8*time**2
        state[3] = 100 - 9.8*time
        state[6] = 1000
        solution = {"t2_vec": time, "x2": state, "acc2_sol": np.zeros(2)}
        np.testing.assert_allclose(stage_two_speed_acceleration(solution, 2),
                                   [np.nan, -9.8, -9.8], equal_nan=True)

    def test_ecef_stationary_trajectory_and_separation_boundary(self):
        from LV_Type_scaled import VLType
        for number, times in ((2, [0., 1., 2.]), (3, [2., 4., 7.])):
            t = np.array(times)
            angle = VLType.omega_earth*t
            radius = VLType.R0 + 200000
            state = np.zeros((7, 3))
            state[0], state[1] = radius*np.cos(angle), radius*np.sin(angle)
            state[3], state[4] = -VLType.omega_earth*state[1], VLType.omega_earth*state[0]
            solution = {f"t{number}_vec": t, f"x{number}": state}
            np.testing.assert_allclose(stage_two_speed_acceleration(solution, number, "ECEF"),
                                       [np.nan, 0., 0.], atol=1e-10, equal_nan=True)


class ResultRenderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Generate the real solver output schema using initial iterates so these
        # regression checks do not depend on IPOPT convergence.
        class InitialValues:
            def __init__(self, opti):
                self.opti = opti

            def value(self, expression):
                return self.opti.debug.value(expression, self.opti.initial())

        cls.results, cls.requests = {}, {}
        for recovery in ("EXP", "ASDS", "RTLS"):
            request = nominal_request(asdict(DispesrionFactorsType()), recovery=recovery)
            with patch.object(ca.Opti, "solve", lambda opti: InitialValues(opti)), \
                 patch.object(ca.Opti, "return_status", return_value="test"), \
                 patch.object(ca.Opti, "stats", return_value={"success": True, "iter_count": 0}):
                cls.results[recovery] = run_optimization(request, None)
            cls.requests[recovery] = request

    def test_csv_exports_real_solver_schema_for_all_recoveries(self):
        import pandas as pd
        from TrajectoryCSV import export_trajectory_csv
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'flight.csv'
            export_trajectory_csv(path, [(recovery, solution, self.requests[recovery]['target_orbit'])
                                        for recovery, solution in self.results.items()])
            frame = pd.read_csv(path, comment='#')
            self.assertEqual(frame.columns[0], 'time_since_launch_s')
            for recovery, solution in self.results.items():
                for phase, number in (('stage1', 1), ('stage2_before_fairing', 2), ('stage2_after_fairing', 3)):
                    np.testing.assert_allclose(frame[f'{recovery}.{phase}.altitude_m'].dropna(),
                                               np.ravel(solution[f'alt{number}_sol'])[np.argsort(np.ravel(solution[f't{number}_vec']), kind='stable')])
                if recovery != 'EXP':
                    self.assertIn(f'{recovery}.booster.Qdyn_pa', frame)
                    self.assertIn(f'{recovery}.booster_controls.thrust_factor', frame)

    def test_export_dialog_can_select_telemetry_without_cases(self):
        import tkinter as tk
        import pandas as pd
        from tkinter import ttk
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            app.cases[0].result = self.results['EXP']
            source = Path(directory) / 'telemetry.csv'
            source.write_text('time_s,speed_mps\n0,0\n1,10\n')
            from TelemetryCSV import load_telemetry_csv
            app.telemetry = load_telemetry_csv(source)
            app.telemetry_shift = 2.
            app.export_data_button.invoke()
            dialog = next(widget for widget in app.root.winfo_children() if isinstance(widget, tk.Toplevel))
            panel = dialog.winfo_children()[0]
            checks = [widget for widget in panel.winfo_children() if isinstance(widget, ttk.Checkbutton)]
            checks[0].invoke()
            self.assertEqual(str(checks[1]['state']), 'disabled')
            buttons = panel.winfo_children()[-1].winfo_children()
            save = next(widget for widget in buttons if widget['text'] == 'Save CSV…')
            output = Path(directory) / 'out.csv'
            with patch('tkinter.filedialog.asksaveasfilename', return_value=str(output)):
                save.invoke()
            frame = pd.read_csv(output, comment='#')
            self.assertFalse(any(key.startswith('Case') for key in frame))
            np.testing.assert_array_equal(frame.iloc[:, 0], [2, 3])
            self.assertIn('Exported', app.status.get())

    def test_paper_results_render_all_recovery_modes(self):
        from PaperResults import draw_paper_results
        for recovery, solution in self.results.items():
            with self.subTest(recovery=recovery):
                figure = Figure(figsize=(7.2, 6.0), constrained_layout=True)
                draw_paper_results(figure, [(solution, 'blue', 'Case 1')])
                FigureCanvasAgg(figure).draw()
                self.assertEqual(len(figure.axes), 3)
                self.assertTrue(figure.axes[0].lines)
                self.assertTrue(figure.axes[1].lines)
                self.assertEqual(len(figure.axes[2].lines), len(figure.axes[1].lines))
                self.assertEqual(len(figure.axes[0].lines), 4 if recovery == 'EXP' else 5)
                if recovery == 'EXP':
                    self.assertFalse(figure.legends)
                else:
                    self.assertEqual([text.get_text() for text in figure.legends[0].texts],
                                     ['Main vehicle', 'Booster'])

    def test_integrated_results_show_all_phases_with_return_dashed(self):
        from TelemetryFrames import eci_to_ecef_velocity
        for recovery, solution in self.results.items():
            with self.subTest(recovery=recovery):
                figure = Figure(figsize=(13, 8), constrained_layout=True)
                draw_integrated_results(figure, [(solution, 'blue', 'Case 1')])
                FigureCanvasAgg(figure).draw()
                self.assertEqual(len(figure.axes), 5)
                for axis in figure.axes:
                    for line in axis.lines:
                        expected_style = ('None' if line.get_marker() == 'o' else
                                          '-.' if 'burn 2 (illustration)' in line.get_label() else
                                          '--' if 'Booster return' in line.get_label() else '-')
                        self.assertEqual(line.get_linestyle(), expected_style)
                        self.assertEqual(line.get_color(), 'blue')
                        self.assertEqual(len(line.get_xdata()), len(line.get_ydata()))
                for axis in figure.axes[:4]:
                    if recovery == 'EXP':
                        self.assertIsNone(axis.get_legend())
                    else:
                        self.assertEqual([text.get_text() for text in axis.get_legend().texts],
                                         ['Main vehicle', 'Booster'])
                altitude = figure.axes[0].lines
                self.assertEqual(sum('Booster return' in line.get_label() for line in altitude), recovery != 'EXP')
                coast = next(line for line in altitude if line.get_label().endswith('Stage 2 coast'))
                self.assertEqual(coast.get_xdata()[0], solution['t1_vec'][-1])
                self.assertEqual(coast.get_xdata()[-1], solution['t2_vec'][0])
                burn_speed = [line for line in figure.axes[1].lines if line.get_label().endswith('Stage 2')][0]
                state = solution['x2']
                np.testing.assert_allclose(burn_speed.get_ydata(), np.linalg.norm(
                    eci_to_ecef_velocity(state[:3], state[3:6], solution['t2_vec']), axis=0))
                if recovery != 'EXP':
                    time, throttle, angle = return_controls(solution, VLType())
                    self.assertAlmostEqual(time[-1], float(np.ravel(solution['t4_vec'])[-1]))
                    self.assertTrue(np.any(throttle == 0.))
                    self.assertTrue(np.any(throttle > 0.))
                    self.assertTrue(np.isnan(angle).any())
                    angle_lines = [line for line in figure.axes[4].lines if 'Booster return' in line.get_label()]
                    landing_start = time[-(len(np.ravel(solution['u4_landing'])) + 1)]
                    landing_samples = (time >= landing_start) & (time < time[-1]) & (throttle > 0.)
                    self.assertTrue(np.isfinite(angle[landing_samples]).all())
                    if recovery == 'RTLS':
                        self.assertTrue(np.isnan(angle[:2]).all())
                        self.assertTrue(np.isfinite(angle[2:4]).all())
                        self.assertTrue(np.isnan(angle[4:][time[4:] < landing_start]).all())
                        np.testing.assert_allclose(throttle[:2], 0.)
                        self.assertEqual(len(angle_lines), 1)
                        finite = np.isfinite(angle_lines[0].get_ydata())
                        self.assertGreaterEqual(max(angle_lines[0].get_xdata()[finite]), landing_start)
                    else:
                        self.assertTrue(np.isnan(angle[time < landing_start]).all())
                        self.assertEqual(len(angle_lines), 1)
                figure.axes[3].set_xlim(100., 150.)
                for axis in figure.axes:
                    np.testing.assert_allclose(axis.get_xlim(), (100., 150.))

    def test_integrated_results_redraw_cases_and_zero_coast(self):
        figure = Figure(figsize=(13, 8), constrained_layout=True)
        solution = deepcopy(self.results['EXP'])
        solution['t2_vec'] -= solution['t2_vec'][0] - solution['t1_vec'][-1]
        self.assertIsNone(second_stage_coast(solution))
        draw_integrated_results(figure, [(solution, 'blue', 'Case 1'),
                                          (self.results['RTLS'], 'red', 'Case 2')])
        self.assertEqual({line.get_color() for line in figure.axes[0].lines}, {'blue', 'red'})
        draw_integrated_results(figure, [(solution, 'blue', 'Case 1')])
        self.assertFalse(any('Booster' in line.get_label() for line in figure.axes[0].lines))
        draw_integrated_results(figure, [])
        self.assertEqual(len(figure.axes), 0)

    def test_all_phases_accept_actual_result_shapes_and_units(self):
        for recovery, solution in self.results.items():
            for phase in ("First stage", "S1 details", "Second stage", "S2 propulsion", "S2 orbit", "Booster"):
                if phase == "Booster" and recovery == "EXP":
                    continue
                with self.subTest(recovery=recovery, phase=phase):
                    figure = Figure(figsize=(12, 7), constrained_layout=True)
                    draw_phase(figure, phase, solution, self.requests[recovery]["target_orbit"])
                    FigureCanvasAgg(figure).draw()
                    self.assertGreaterEqual(len(figure.axes), 6)
                    if phase == "Booster":
                        np.testing.assert_allclose(figure.axes[3].lines[0].get_ydata(), solution["x4"][:, 4] / 1000)
                        self.assertEqual(len(figure.axes), 7)
                        self.assertEqual(figure.axes[6].get_ylabel(), "Heat flux [kW/m²]")
                        from Atmosphere_Type import AtmosphereType
                        rho = np.asarray(AtmosphereType.rho_fun(np.asarray(solution["alt4_sol"]).ravel())).ravel()
                        expected = 2e-4 * np.sqrt(rho) * np.linalg.norm(solution["x4"][:, 2:4], axis=1)**3 / 1000
                        np.testing.assert_allclose(figure.axes[6].lines[0].get_ydata(), expected)
                    if phase == "Second stage":
                        np.testing.assert_allclose(figure.axes[3].lines[0].get_ydata(), np.linalg.norm(solution["u2"], axis=0) / 1000)
                    if phase == "S1 details":
                        np.testing.assert_allclose(figure.axes[0].lines[0].get_xdata(), solution["t1_vec"][:-1])
                        np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), solution["Isp1_sol"])
                        np.testing.assert_allclose(figure.axes[2].lines[0].get_ydata(), np.rad2deg(solution["u1"][1]))
                    if phase == "S2 propulsion":
                        self.assertEqual(len(figure.axes[0].lines), 2 +
                                         (second_burn_history(solution, self.requests[recovery]['target_orbit']) is not None))
                        np.testing.assert_allclose(figure.axes[0].lines[1].get_xdata(), solution["t3_vec"][:-1])
                        np.testing.assert_allclose(figure.axes[3].lines[0].get_ydata(), solution["u2"][0] / 1000)
                    if phase == "S2 orbit":
                        np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), np.linalg.norm(solution["x2"][:3], axis=0) / 1000)

    def make_app(self, directory):
        try:
            import tkinter as tk
        except ImportError as exc:
            self.skipTest(str(exc))
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        root.withdraw()
        def cleanup():
            try:
                if not root.winfo_exists():
                    return
            except tk.TclError:
                return
            # Flush queued Matplotlib draws before deleting their Tk commands.
            root.update_idletasks()
            for callback in root.tk.splitlist(root.tk.call('after', 'info')):
                root.after_cancel(callback)
            root.destroy()
        self.addCleanup(cleanup)
        return OptimizationApp(root, output_root=directory)

    def test_sensitivity_tab_restores_reports_steps_and_marks_changed_baselines(self):
        from PayloadSensitivity import compute_sampled_sensitivities
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            app.payload_mass.set('1234')
            app.site_variables['latitude'].set('34')
            request = app.sensitivity_form_request()
            self.assertEqual(request['payload_mass_predefined'], -1)
            app.cases[0].sensitivity_settings = {'SecondStageIsp': .01}
            solve = Mock(side_effect=[{'success': True, 'payload_mass': 10000},
                                      {'success': True, 'payload_mass': 9900},
                                      {'success': True, 'payload_mass': 10100}])
            report = compute_sampled_sensitivities(request, app.cases[0].sensitivity_settings, solve=solve)
            app.cases[0].sensitivity_report = report
            app.render_sensitivity_report()
            app.notebook.select(app.tabs['Sensitivity'])
            self.assertEqual(len(app.sensitivity_table.get_children()), 1)
            self.assertIn('10,000.00 kg', app.sensitivity_summary.get())
            self.assertTrue(app.save_state())
            restored = self.make_app(directory)
            self.assertEqual(restored.cases[0].sensitivity_report, report)
            self.assertEqual(restored.cases[0].sensitivity_settings, {'SecondStageIsp': .01})
            self.assertEqual(restored.notebook.tab(restored.notebook.select(), 'text'), 'Sensitivity')
            self.assertEqual(len(restored.sensitivity_table.get_children()), 1)
            restored.orbit_variables['inclination'].set('70')
            self.assertIn('Inputs changed', restored.sensitivity_summary.get())
            restored.select_case(1)
            self.assertEqual(restored.sensitivity_table.get_children(), ())
            restored.select_case(0)
            self.assertEqual(len(restored.sensitivity_table.get_children()), 1)
            restored.reset_gui()
            self.assertIsNone(restored.cases[0].sensitivity_report)
            self.assertEqual(restored.sensitivity_table.get_children(), ())

    def test_sensitivity_gui_cancellation_retains_partial_report_and_original_case(self):
        from PayloadSensitivity import compute_sampled_sensitivities
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            case = app.cases[0]
            case.result = self.results['EXP']
            case.request = self.requests['EXP']
            original = case.result
            case.sensitivity_settings = {'SecondStageIsp': .01}
            report = compute_sampled_sensitivities(
                app.sensitivity_form_request(), case.sensitivity_settings,
                solve=Mock(side_effect=[{'success': True, 'payload_mass': 10000},
                                        {'success': True, 'payload_mass': 9900},
                                        {'success': True, 'payload_mass': 10100}]))
            report['termination'] = 'Running'
            report['evaluations'] = 2
            report['rows'][0].update(plus_payload=None, derivative=None, delta_payload=None,
                                     percent=None, status='Running')
            process = Mock(poll=Mock(return_value=None))

            def start(command, **kwargs):
                (Path(command[-1]) / 'sensitivity_report.json').write_text(json.dumps(report))
                return process

            with patch('OptimizationGUI.subprocess.Popen', side_effect=start):
                app.sample_sensitivity_button.invoke()
            self.assertEqual(str(app.sample_sensitivity_button['state']), 'disabled')
            self.assertIn('2/3 solves', app.status.get())
            app.cancel()
            app.root.after_cancel(app.poll_id)
            process.poll.return_value = -15
            app.poll()
            self.assertIs(case.result, original)
            self.assertEqual(case.sensitivity_report['rows'][0]['status'], 'Cancelled')
            self.assertIsNone(case.sensitivity_report['rows'][0]['derivative'])
            self.assertIn('partial results', case.sensitivity_report['termination'])
            self.assertEqual(str(app.sample_sensitivity_button['state']), 'normal')
            restored = self.make_app(directory)
            self.assertEqual(restored.cases[0].sensitivity_report, case.sensitivity_report)

    def test_promoted_builtin_restores_a_legacy_custom_library(self):
        from GUIState import write_gui_state
        from VehicleDefinitions import vehicle_from_editor, vehicle_editor_values
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            state = app.state_snapshot()
            definition = vehicle_from_editor('Falcon 9 True', vehicle_editor_values(5))
            state['custom_vehicles'] = [definition]
            state['cases'][0]['draft']['vehicle'] = 'Falcon 9 True'
            state['cases'][0]['draft']['vehicle_definition'] = definition
            state['selected_case'] = 0
            path = app.state_path
            app.close()
            write_gui_state(path, state)
            restored = self.make_app(directory)
            self.assertEqual(restored.vehicle.get(), 'Falcon 9 True')
            self.assertEqual(restored.vehicles['Falcon 9 True'], 5)
            self.assertEqual(restored.form_request()['configuration'], 5)
            self.assertEqual(restored.state_snapshot()['custom_vehicles'], [])

    def test_custom_vehicle_selection_and_library_survive_restart(self):
        from VehicleDefinitions import vehicle_editor_values, vehicle_from_editor
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            app.vehicle.set('Starship V3')
            definition = vehicle_from_editor('Research rocket', vehicle_editor_values(3))
            app.add_vehicle(definition)
            self.assertEqual(app.vehicle.get(), 'Research rocket')
            self.assertEqual(app.form_request()['configuration'], definition)
            self.assertIn('3,650 t', app.dispersion_labels['FirstStage_PropMass']['text'])
            app.select_case(1)
            self.assertEqual(app.vehicle.get(), 'Falcon 9')
            app.close()
            restored = self.make_app(directory)
            self.assertEqual(restored.vehicles['Research rocket'], definition)
            self.assertIn('Research rocket', restored.vehicle_combo['values'])
            restored.select_case(0)
            self.assertEqual(restored.vehicle.get(), 'Research rocket')
            self.assertEqual(restored.form_request()['configuration'], definition)
            restored.reset_gui()
            self.assertEqual(restored.vehicle.get(), 'Falcon 9')
            self.assertEqual(restored.vehicles, dict(BUILTIN_VEHICLES))
            self.assertEqual(restored.state_snapshot()['custom_vehicles'], [])

    def test_delete_vehicle_button_protects_standards_and_updates_cases(self):
        from VehicleDefinitions import vehicle_editor_values, vehicle_from_editor
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            self.assertEqual(str(app.delete_vehicle_button['state']), 'disabled')
            app.add_vehicle(vehicle_from_editor('Delete me', vehicle_editor_values(1)))
            self.assertEqual(str(app.delete_vehicle_button['state']), 'normal')
            app.cases[1].draft = deepcopy(app.capture_inputs())
            app.set_running(True)
            self.assertEqual(str(app.delete_vehicle_button['state']), 'disabled')
            app.set_running(False)
            self.assertEqual(str(app.delete_vehicle_button['state']), 'normal')
            app.delete_vehicle_button.invoke()
            self.assertNotIn('Delete me', app.vehicles)
            self.assertEqual(app.vehicle.get(), 'Falcon 9')
            self.assertEqual(str(app.delete_vehicle_button['state']), 'disabled')
            for case in app.cases:
                self.assertEqual(case.draft['vehicle'], 'Falcon 9')
                self.assertNotIn('vehicle_definition', case.draft)
            app.save_state()
            restored = self.make_app(directory)
            self.assertNotIn('Delete me', restored.vehicles)

    def test_vehicle_edit_refreshes_nominals_and_preserves_history_after_restart(self):
        from VehicleDefinitions import vehicle_editor_values, vehicle_from_editor
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            original = vehicle_from_editor('Research rocket', vehicle_editor_values(1))
            app.add_vehicle(original)
            case = app.cases[0]
            case.computed_inputs = deepcopy(app.capture_inputs())
            case.request = app.form_request()
            case.result = deepcopy(self.results['EXP'])
            case.result['configuration'] = deepcopy(original)
            app.select_case(1)
            app.vehicle.set('Research rocket')
            app.select_case(0)
            changed = vehicle_from_editor('Research rocket', dict(vehicle_editor_values(1), EmptyFirstStageMass='30'))
            app.update_vehicle('Research rocket', changed)
            self.assertTrue(case.edited)
            self.assertIn('edited inputs', app.case_status[0].get())
            self.assertIn('30 t', app.dispersion_labels['FirstStage_EmptyMass']['text'])
            self.assertEqual(app.form_request()['configuration'], changed)
            self.assertEqual(case.request['configuration'], original)
            renamed = dict(changed, name='Renamed rocket')
            app.update_vehicle('Research rocket', renamed)
            self.assertEqual(app.cases[1].draft['vehicle'], 'Renamed rocket')
            app.close()
            restored = self.make_app(directory)
            self.assertEqual(restored.vehicle.get(), 'Renamed rocket')
            self.assertTrue(restored.cases[0].edited)
            self.assertEqual(restored.cases[0].request['configuration'], original)
            self.assertEqual(restored.form_request()['configuration'], renamed)

    def test_close_reopen_restores_cases_telemetry_and_display(self):
        from TelemetryCSV import load_telemetry_csv
        with tempfile.TemporaryDirectory() as directory:
            telemetry_path = Path(directory) / "telemetry.csv"
            telemetry_path.write_text("time_s,altitude_m,speed_mps\n0,10,10\n10,100,100\n")
            app = self.make_app(directory)
            for index in range(len(app.cases)):
                app.select_case(index)
                app.payload_mass.set(str(12000 + index * 100))
                app.orbit_variables["apogee"].set(str(300 + index * 100))
                app.variables["FirstStageThrust"].set(str(1 + index / 10))
            app.vehicle.set("Starship")
            app.recovery.set(next(key for key, value in RECOVERY.items() if value == "RTLS"))
            app.orbit_variables["inclination"].set("")  # Preserve incomplete edits too.
            case = app.cases[0]
            case.result = self.results["ASDS"]
            case.request = self.requests["ASDS"]
            case.computed_inputs = default_case_inputs()
            case.state = "Complete"
            case.color = "#123456"
            app.case_visible[1].set(False)
            app.telemetry = load_telemetry_csv(telemetry_path)
            app.telemetry_color = "#654321"
            app.telemetry_primary.set("Stage 2")
            app.telemetry_shift = -3.25
            app.telemetry_shift_input.set("-4.")  # Pending entry is distinct from applied shift.
            app.refresh_comparison()
            app.notebook.select(app.tabs["S2 orbit"])
            expected = [deepcopy(item.draft) for item in app.cases]
            app.close()  # Closing must flush without waiting for the debounce timer.
            restored = self.make_app(directory)
            self.assertEqual(restored.selected_case, 3)
            self.assertEqual(restored.capture_inputs(), expected[3])
            self.assertEqual([item.draft for item in restored.cases], expected)
            self.assertEqual(restored.cases[0].color, "#123456")
            self.assertEqual([item.get() for item in restored.case_visible], [True, False, True, True])
            np.testing.assert_array_equal(restored.cases[0].result["x2"], case.result["x2"])
            self.assertEqual(restored.cases[0].request, case.request)
            self.assertTrue(restored.cases[0].edited)
            self.assertEqual(restored.telemetry.path, telemetry_path)
            self.assertEqual(restored.telemetry_color, "#654321")
            self.assertEqual(restored.telemetry_primary.get(), "Stage 2")
            self.assertEqual(restored.telemetry_shift, -3.25)
            self.assertEqual(restored.telemetry_shift_input.get(), "-4.")
            self.assertEqual(restored.notebook.tab(restored.notebook.select(), "text"), "S2 orbit")
            self.assertTrue(restored.figures["Second stage"].axes[0].lines)
            self.assertEqual(restored.notebook.tab(restored.tabs["Booster"], "state"), "normal")

    def test_manual_state_file_save_load_and_failed_load_rollback(self):
        from GUIState import read_gui_state
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            exported = Path(directory) / "saved_state.json"
            app.payload_mass.set("12345")
            app.vehicle.set("Starship V3")
            app.select_case(1)
            app.orbit_variables["apogee"].set("450")
            with patch("tkinter.filedialog.asksaveasfilename", return_value=str(exported)):
                app.save_state_file()
            self.assertTrue(exported.exists())
            self.assertEqual(read_gui_state(exported)["cases"][0]["draft"]["payload_mass"], "12345")

            app.select_case(0)
            app.payload_mass.set("999")
            with patch("tkinter.filedialog.askopenfilename", return_value=str(exported)):
                app.load_state_file()
            self.assertEqual(app.selected_case, 1)
            app.select_case(0)
            self.assertEqual(app.payload_mass.get(), "12345")
            self.assertEqual(app.vehicle.get(), "Starship V3")
            self.assertEqual(read_gui_state(app.state_path)["selected_case"], 1)

            corrupt = Path(directory) / "corrupt.json"
            corrupt.write_text("{broken")
            app.payload_mass.set("54321")
            with (patch("tkinter.filedialog.askopenfilename", return_value=str(corrupt)),
                  patch("tkinter.messagebox.showerror") as error):
                app.load_state_file()
            self.assertEqual(app.payload_mass.get(), "54321")
            error.assert_called_once()

    def test_reset_gui_persists_defaults_and_keeps_run_files(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            history = Path(directory) / "previous_run"
            history.mkdir()
            artifact = history / "inputs.json"
            artifact.write_text('{"payload_mass_predefined": 12500}')
            app.select_case(1)
            app.payload_mass.set("12500")
            app.cases[0].result = self.results["ASDS"]
            app.cases[0].request = self.requests["ASDS"]
            app.cases[0].computed_inputs = default_case_inputs()
            app.case_visible[0].set(False)
            app.telemetry_shift = 42
            app.telemetry_visible.set(False)
            app.reset_gui_button.invoke()
            self.assertTrue(artifact.exists())
            self.assertEqual(app.capture_inputs(), default_case_inputs())
            app.close()
            restored = self.make_app(directory)
            self.assertEqual(restored.selected_case, 0)
            for case in restored.cases:
                self.assertEqual(case.draft, default_case_inputs())
                self.assertIsNone(case.result)
                self.assertIsNone(case.computed_inputs)
            self.assertEqual([c.color for c in restored.cases], ["#0072B2", "#D55E00", "#009E73", "#E69F00"])
            self.assertTrue(all(v.get() for v in restored.case_visible))
            self.assertIsNone(restored.telemetry)
            self.assertTrue(restored.telemetry_visible.get())
            self.assertEqual(restored.telemetry_shift, 0)
            self.assertEqual(restored.telemetry_shift_input.get(), "0")
            self.assertEqual(restored.notebook.tab(restored.tabs["Booster"], "state"), "hidden")

    def test_missing_telemetry_keeps_settings_and_corrupt_state_uses_defaults(self):
        from TelemetryCSV import load_telemetry_csv
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            path = Path(directory) / "telemetry.csv"
            path.write_text("time_s,speed_mps\n0,10\n10,100\n")
            app.telemetry = load_telemetry_csv(path)
            app.payload_mass.set("13500")
            app.close()
            path.unlink()
            restored = self.make_app(directory)
            self.assertEqual(restored.payload_mass.get(), "13500")
            self.assertIsNone(restored.telemetry)
            self.assertIn("Telemetry could not be reopened", restored.status.get())
            restored.close()
            (Path(directory) / "gui_state.json").write_text('{broken')
            defaults = self.make_app(directory)
            self.assertEqual(defaults.capture_inputs(), default_case_inputs())
            self.assertIn("Could not restore", defaults.status.get())

    def test_autosave_and_close_during_recompute_preserve_previous_result(self):
        from GUIState import read_gui_state
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            case = app.cases[0]
            case.result = self.results["EXP"]
            case.request = self.requests["EXP"]
            case.computed_inputs = default_case_inputs()
            app.payload_mass.set("14000")
            self.assertIsNotNone(app.save_id)
            callback = app.root.tk.call("after", "info", app.save_id)[0]
            app.root.tk.call(callback)  # Execute the scheduled callback without sleeping.
            self.assertEqual(read_gui_state(app.state_path)["cases"][0]["draft"]["payload_mass"], "14000")
            case.state = "Computing (previous result retained)"
            app.process = Mock(poll=Mock(return_value=None))
            with patch.object(app, "cancel") as cancel:
                app.close()
            cancel.assert_called_once()
            restored = self.make_app(directory)
            self.assertEqual(restored.cases[0].state, "Interrupted; previous result retained")
            self.assertEqual(restored.payload_mass.get(), "14000")
            np.testing.assert_array_equal(restored.cases[0].result["x1"], case.result["x1"])
            self.assertIsNone(restored.process)

    def test_launch_sites_case_switch_persistence_custom_and_legacy_defaults(self):
        from LaunchSites import launch_site_inputs
        from GUIState import read_gui_state, write_gui_state
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            app.launch_site.set("Vandenberg")
            app.choose_launch_site()
            self.assertEqual(app.capture_inputs()["launch_site"], launch_site_inputs("Vandenberg"))
            self.assertEqual(app.orbit_variables["inclination"].get(), "28.6")
            app.select_case(1)
            app.launch_site.set("North Pole")
            app.choose_launch_site()
            self.assertEqual(app.site_variables["latitude"].get(), "90.0")
            app.site_variables["longitude"].set("45")
            self.assertEqual(app.launch_site.get(), "Custom")
            app.site_variables["altitude"].set("")
            app.close()
            restored = self.make_app(directory)
            self.assertEqual(restored.selected_case, 1)
            self.assertEqual(restored.launch_site.get(), "Custom")
            self.assertEqual(restored.site_variables["altitude"].get(), "")
            restored.select_case(0)
            self.assertEqual(restored.capture_inputs()["launch_site"], launch_site_inputs("Vandenberg"))
            restored.reset_gui()
            self.assertEqual(restored.capture_inputs()["launch_site"], launch_site_inputs())
            restored.close()
            path = Path(directory) / "gui_state.json"
            state = read_gui_state(path)
            for case in state["cases"]:
                case["draft"].pop("launch_site")
            state["cases"][0]["computed_inputs"] = deepcopy(state["cases"][0]["draft"])
            write_gui_state(path, state)
            legacy = self.make_app(directory)
            self.assertEqual(legacy.capture_inputs()["launch_site"], launch_site_inputs())
            self.assertFalse(legacy.cases[0].edited)

    def fit_bundle(self):
        request = nominal_request(asdict(DispesrionFactorsType()), payload_mass=12500)
        solution = deepcopy(self.results['EXP'])
        solution['payload_mass'] = 12500
        errors = {'stage1.speed': {'rmse': 20., 'unit': 'm/s', 'samples': 20, 'coverage': 1.}}
        baseline = dict(score=2., data_score=2., request=request, solution=solution, evaluation=1,
                        errors=errors, synchronization=dict(phase='stage1', shift=0.))
        best = deepcopy(baseline)
        best['request']['dispersion']['FirstStageThrust'] = 1.05
        best['solution']['dispersion']['FirstStageThrust'] = 1.05
        best['score'] = best['data_score'] = .5
        best['errors']['stage1.speed']['rmse'] = 10.
        best['synchronization']['shift'] = -2.5
        return dict(best=best, baseline=baseline, evaluations=3, termination='Evaluation budget reached',
                    parameters=['FirstStageThrust'], bounds={'FirstStageThrust': [.9, 1.1]},
                    history=[dict(evaluation=1, score=2., status='OK'), dict(evaluation=3, score=.5, status='OK')])

    def fit_gui_setup(self, directory):
        from TelemetryCSV import load_telemetry_csv
        app = self.make_app(directory)
        path = Path(directory) / 'telemetry.csv'
        path.write_text('time_s,speed_mps,altitude_m\n0,0,0\n5,10,10\n10,50,200\n20,100,1000\n')
        app.telemetry = load_telemetry_csv(path)
        app.refresh_comparison()
        options = dict(parameters=['FirstStageThrust'], bounds={'FirstStageThrust': [.9, 1.1]},
                       max_evaluations=8, altitude_scale=1000., speed_scale=25., regularization=.01)
        return app, options

    def test_fit_gui_loads_best_in_destination_syncs_and_persists_report(self):
        with tempfile.TemporaryDirectory() as directory:
            app, options = self.fit_gui_setup(directory)
            bundle = self.fit_bundle()
            app.cases[0].result = bundle['baseline']['solution']
            app.cases[0].request = bundle['baseline']['request']
            app.cases[0].computed_inputs = app.capture_inputs()
            original = app.cases[0].result
            self.assertEqual(str(app.fit_button['state']), 'normal')
            def start(command, **kwargs):
                self.assertTrue(command[1].endswith('DispersionFit.py'))
                folder = Path(command[-1])
                settings = json.loads((folder/'fit_inputs.json').read_text())
                self.assertEqual(settings['telemetry']['groups']['primary']['speed'], [0,10,50,100])
                self.assertEqual(settings['acceleration_scale'], 1.)
                self.assertEqual(settings['pressure_scale'], 5.)
                with (folder/'fit_result.pickle').open('wb') as stream:
                    pickle.dump(bundle, stream)
                return Mock(poll=Mock(return_value=0))
            with patch('OptimizationGUI.subprocess.Popen', side_effect=start):
                app.start_fit(options, 1)
            self.assertIs(app.cases[0].result, original)
            self.assertEqual(app.selected_case, 1)
            self.assertEqual(float(app.variables['FirstStageThrust'].get()), 1.05)
            self.assertEqual(float(app.payload_mass.get()), 12500)
            self.assertEqual(app.telemetry_shift, -2.5)
            self.assertEqual(app.notebook.tab(app.notebook.select(), 'text'), 'Fit results')
            self.assertIn('Telemetry errors', app.fit_report_view.get('1.0','end'))
            self.assertEqual(len(app.figures['First stage'].axes[2].lines), 3)
            self.assertTrue((app.run_dir/'fit_report.json').exists())
            app.close()
            restored = self.make_app(directory)
            self.assertEqual(restored.cases[1].fit_report['best']['score'], .5)
            self.assertEqual(restored.notebook.tab(restored.notebook.select(), 'text'), 'Fit results')

    def test_fit_dialog_switches_to_physical_parameters_and_converts_units(self):
        from tkinter import ttk
        with tempfile.TemporaryDirectory() as directory:
            app, _ = self.fit_gui_setup(directory)
            app.start_fit = Mock()
            app.open_fit_dialog()
            def descendants(widget):
                for child in widget.winfo_children():
                    yield child
                    yield from descendants(child)
            widgets = list(descendants(app.root))
            physical = next(w for w in widgets if isinstance(w, ttk.Radiobutton)
                            and w.cget('value') == 'vehicle')
            physical.invoke()
            self.assertEqual(app.cases[0].fit_settings['fit_mode'], 'vehicle')
            self.assertIn('Booster_MaxDynamicPressure', app.cases[0].fit_settings['parameters'])
            widgets = list(descendants(app.root))
            next(w for w in widgets if isinstance(w, ttk.Button) and w.cget('text') == 'Start search').invoke()
            options, _ = app.start_fit.call_args.args
            self.assertEqual(options['fit_mode'], 'vehicle')
            self.assertAlmostEqual(options['bounds']['FirstStage_SL_Thrust'][0], .8 * VLType().FirstStage_SL_Thrust)
            self.assertAlmostEqual(options['bounds']['Booster_MaxDynamicPressure'][0], .8 * VLType().Booster_MaxDynamicPressure)

    def test_physical_fit_destination_keeps_vehicle_on_rerun_and_session_restore(self):
        from DispersionFit import prepare_fit_request
        with tempfile.TemporaryDirectory() as directory:
            app, options = self.fit_gui_setup(directory)
            bundle = self.fit_bundle()
            bundle['settings'] = {'fit_mode': 'vehicle'}
            bundle['parameters'] = ['FirstStage_SL_Thrust']
            bundle['bounds'] = {'FirstStage_SL_Thrust': [6e6, 9e6]}
            for name in ('baseline', 'best'):
                request = prepare_fit_request(bundle[name]['request'], 'vehicle')
                bundle[name]['request'] = request
                bundle[name]['solution']['configuration'] = request['configuration']
                bundle[name]['solution']['dispersion'] = request['dispersion']
            expected = bundle['best']['request']['configuration']['parameters']['FirstStage_SL_Thrust']
            options.update(fit_mode='vehicle', parameters=['FirstStage_SL_Thrust'],
                           bounds={'FirstStage_SL_Thrust': [6e6, 9e6]})
            def start(command, **kwargs):
                folder = Path(command[-1])
                settings = json.loads((folder/'fit_inputs.json').read_text())
                self.assertIsInstance(settings['base_request']['configuration'], dict)
                with (folder/'fit_result.pickle').open('wb') as stream:
                    pickle.dump(bundle, stream)
                return Mock(poll=Mock(return_value=0))
            with patch('OptimizationGUI.subprocess.Popen', side_effect=start):
                app.start_fit(options, 1)
            self.assertEqual(app.selected_case, 1)
            self.assertIn(' fitted', app.vehicle.get())
            self.assertEqual(app.form_request()['configuration']['parameters']['FirstStage_SL_Thrust'], expected)
            self.assertEqual(float(app.variables['FirstStageThrust'].get()), 1.)
            self.assertIn('Vehicle parameters', app.fit_report_view.get('1.0', 'end'))
            app.close()
            restored = self.make_app(directory)
            self.assertEqual(restored.form_request()['configuration']['parameters']['FirstStage_SL_Thrust'], expected)

    def test_cancelled_fit_keeps_checkpoint_and_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            app, options = self.fit_gui_setup(directory)
            process = Mock(poll=Mock(return_value=None))
            with patch('OptimizationGUI.subprocess.Popen', return_value=process):
                app.start_fit(options, 0)
            self.assertEqual(str(app.fit_button['state']), 'disabled')
            (app.run_dir/'fit_progress.json').write_text(json.dumps(dict(evaluation=4,max_evaluations=8,best_score=.5)))
            app.poll_fit_progress()
            self.assertIn('4/8', app.status.get())
            with (app.run_dir/'fit_best.pickle').open('wb') as stream:
                pickle.dump(self.fit_bundle(), stream)
            app.cancel()
            process.terminate.assert_called_once()
            app.root.after_cancel(app.poll_id)
            process.poll.return_value = -15
            app.poll()
            self.assertEqual(app.cases[0].fit_report['best']['score'], .5)
            self.assertIn('Cancelled', app.cases[0].fit_report['termination'])
            self.assertEqual(float(app.variables['FirstStageThrust'].get()), 1.05)

    def test_failed_fit_preserves_existing_case(self):
        with tempfile.TemporaryDirectory() as directory:
            app, options = self.fit_gui_setup(directory)
            original = self.fit_bundle()['baseline']
            case = app.cases[0]
            case.result, case.request = original['solution'], original['request']
            with patch('OptimizationGUI.subprocess.Popen', return_value=Mock(poll=Mock(return_value=1))):
                app.start_fit(options, 0)
            self.assertIs(case.result, original['solution'])
            self.assertIn('previous result retained', case.state)
            self.assertIsNone(case.fit_report)

    def fake_worker(self, result):
        def start(command, **kwargs):
            directory = Path(command[-1])
            filename = "solution.pickle" if result["success"] else "solution_Failed.pickle"
            with (directory / filename).open("wb") as stream:
                pickle.dump(result, stream)
            return Mock(poll=Mock(return_value=0))
        return start

    def test_gui_run_edits_dynamic_booster_tab_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            self.assertEqual(len(app.variables), len(asdict(DispesrionFactorsType())))
            self.assertEqual(app.notebook.tab(app.tabs["Booster"], "state"), "hidden")
            self.assertEqual(float(app.orbit_variables["apogee"].get()), 200.0)
            app.orbit_variables["apogee"].set("420")
            app.orbit_variables["perigee"].set("415")
            app.orbit_variables["inclination"].set("51.6")
            app.variables["FirstStageThrust"].set("1.02")
            app.recovery.set("ASDS — Drone ship")
            with patch("OptimizationGUI.subprocess.Popen", side_effect=self.fake_worker(self.results["ASDS"])):
                app.run()
            saved = json.loads((app.run_dir / "inputs.json").read_text())
            self.assertEqual(saved["dispersion"]["FirstStageThrust"], 1.02)
            self.assertEqual(saved["target_orbit"]["apogee"], 6798137.0)
            self.assertEqual(saved["target_orbit"]["perigee"], 6793137.0)
            self.assertAlmostEqual(saved["target_orbit"]["i"], np.deg2rad(51.6))
            self.assertIn("420 × 415 km · 51.6°", app.summary.get())
            target_lines = [line for line in app.figures["Second stage"].axes[5].lines
                            if len(line.get_xdata()) == 2 and line.get_linestyle() in (":", "-.")]
            np.testing.assert_allclose(target_lines[0].get_ydata(), [420, 420])
            np.testing.assert_allclose(target_lines[1].get_ydata(), [415, 415])
            self.assertEqual(app.notebook.tab(app.tabs["Booster"], "state"), "normal")
            self.assertIsNotNone(app.result)
            self.assertIn("Payload:", app.summary.get())
            expected_remaining = second_stage_propellant_remaining(app.cases[0].result)
            expected_label = f"S2 propellant left (est.): {expected_remaining:,.1f} kg"
            self.assertIn(expected_label, app.summary.get())
            self.assertIn(expected_label, app.case_status[0].get())
            app.variables["SecondStage_EmptyMass"].set("1000")
            self.assertIn(expected_label, app.case_status[0].get())
            app.recovery.set("EXP — Expendable")
            failed = {"success": False, "return_status": "Maximum_Iterations_Exceeded"}
            with patch("OptimizationGUI.subprocess.Popen", side_effect=self.fake_worker(failed)):
                app.run()
            self.assertIsNone(app.result)
            self.assertIn("did not converge", app.status.get())
            self.assertEqual(app.notebook.tab(app.tabs["Booster"], "state"), "normal")
            self.assertEqual(app.cases[0].request["recovery"], "ASDS")
            self.assertIn("previous result retained", app.case_status[0].get())
            self.assertEqual(str(app.run_button["state"]), "normal")
            app.reset_defaults()
            self.assertEqual(float(app.variables["FirstStageThrust"].get()), 1.0)

    def test_fourth_case_run_export_restore_and_reset(self):
        from GUIState import read_gui_state
        from TrajectoryCSV import export_trajectory_csv
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            app.select_case(3)
            self.assertEqual(app.run_button['text'], 'Run Case 4')
            app.import_case_settings(3, 0)
            result = deepcopy(self.results['EXP'])
            with patch('OptimizationGUI.subprocess.Popen', side_effect=self.fake_worker(result)):
                app.run(use_builtin_guess=True)
            fourth = app.cases[3]
            self.assertIsNotNone(fourth.result)
            self.assertEqual(app.run_button['text'], 'Recompute Case 4')
            self.assertIn('Case 4', app.summary.get())
            self.assertEqual(app.figures['First stage'].axes[0].lines[0].get_label(), 'Case 4')
            output = Path(directory) / 'fourth.csv'
            export_trajectory_csv(output, [(fourth.name, fourth.result, fourth.request['target_orbit'])])
            self.assertIn('Case 4.stage1.mass_kg', pd.read_csv(output, comment='#'))
            app.case_visible[3].set(False)
            app.refresh_comparison()
            self.assertEqual(len(app.figures['First stage'].axes), 0)
            app.case_visible[3].set(True)
            app.save_state()
            restored = self.make_app(directory)
            self.assertEqual(restored.selected_case, 3)
            self.assertEqual(len(read_gui_state(app.state_path)['cases']), 4)
            np.testing.assert_array_equal(restored.cases[3].result['x1'], fourth.result['x1'])
            restored.reset_gui()
            self.assertEqual(len(restored.cases), 4)
            self.assertTrue(all(case.result is None for case in restored.cases))

    def test_three_cases_overlay_colors_visibility_and_recomputation(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            self.assertEqual(len(app.cases), 4)
            self.assertEqual(len({c.color for c in app.cases}), 4)
            for index, recovery in enumerate(("EXP", "ASDS", "RTLS")):
                app.select_case(index)
                self.assertEqual(app.payload_mass.get(), "-1")
                app.payload_mass.set(str(10000 + index * 1000))
                app.variables["FirstStageThrust"].set(str(1 + index / 100))
                app.recovery.set(next(label for label in (
                    "EXP — Expendable", "ASDS — Drone ship", "RTLS — Return to launch site")
                    if label.startswith(recovery)))
                result = dict(self.results[recovery], payload_mass=10000 + index * 1000)
                with patch("OptimizationGUI.subprocess.Popen", side_effect=self.fake_worker(result)):
                    app.run()
                self.assertIsNotNone(app.cases[index].result)
                self.assertEqual(app.cases[index].request["payload_mass_predefined"], 10000 + index * 1000)
                saved = json.loads((app.run_dir / "inputs.json").read_text())
                self.assertEqual(saved["payload_mass_predefined"], 10000 + index * 1000)
            first = app.figures["First stage"]
            self.assertEqual(len(first.axes), 7)  # Just one shared steering axis.
            self.assertEqual(len(first.axes[0].lines), 3)
            self.assertEqual(len(first.axes[6].lines), 3)
            self.assertEqual([line.get_color() for line in first.axes[0].lines],
                             [case.color for case in app.cases[:3]])
            self.assertEqual([line.get_label() for line in first.axes[0].lines],
                             [case.name for case in app.cases[:3]])
            self.assertEqual(len(app.figures["Booster"].axes[0].lines), 2)
            self.assertEqual(len(app.figures["Booster"].axes[6].lines), 2)
            self.assertEqual([curve.get_color() for curve in app.figures["Booster"].axes[6].lines],
                             [app.cases[1].color, app.cases[2].color])
            burn_count = sum(second_burn_history(case.result, case.request['target_orbit']) is not None
                             for case in app.cases if case.result is not None)
            self.assertEqual(len(app.figures["Second stage"].axes[0].lines), 6 + burn_count)
            for tab, count in (("S1 details", 3), ("S2 propulsion", 6), ("S2 orbit", 6)):
                self.assertEqual(app.notebook.tab(app.tabs[tab], "state"), "normal")
                self.assertEqual(len(app.figures[tab].axes[0].lines),
                                 count + (burn_count if tab.startswith("S2") else 0))
                self.assertEqual(app.figures[tab].axes[0].lines[-1].get_color(), app.cases[2].color)

            app.case_visible[1].set(False)
            app.refresh_comparison()
            self.assertEqual(len(first.axes[0].lines), 2)
            self.assertEqual(len(app.figures["Booster"].axes[0].lines), 1)
            with patch("tkinter.colorchooser.askcolor", return_value=((128, 0, 128), "#800080")):
                app.choose_color(2)
            self.assertEqual(first.axes[0].lines[-1].get_color(), "#800080")
            self.assertEqual(app.figures["Booster"].axes[0].lines[0].get_color(), "#800080")
            app.case_visible[2].set(False)
            app.refresh_comparison()
            self.assertEqual(app.notebook.tab(app.tabs["Booster"], "state"), "hidden")
            app.case_visible[0].set(False)
            app.refresh_comparison()
            self.assertEqual(len(first.axes), 0)
            for tab in ("S1 details", "S2 propulsion", "S2 orbit"):
                self.assertEqual(len(app.figures[tab].axes), 0)
            self.assertIn("No cases displayed", app.summary.get())

            # Unsubmitted edits survive switching, including incomplete text.
            app.select_case(0)
            app.variables["FirstStageIsp"].set("")
            app.select_case(1)
            self.assertEqual(float(app.variables["FirstStageThrust"].get()), 1.01)
            self.assertEqual(app.payload_mass.get(), "11000")
            other_result = app.cases[1].result
            app.select_case(0)
            self.assertEqual(app.variables["FirstStageIsp"].get(), "")
            self.assertEqual(app.payload_mass.get(), "10000")
            self.assertTrue(app.cases[0].edited)
            self.assertEqual(app.cases[0].request["dispersion"]["FirstStageIsp"], 1.0)
            app.variables["FirstStageIsp"].set("1.05")
            app.case_visible[0].set(True)
            replacement = dict(self.results["EXP"], payload_mass=15000)
            with patch("OptimizationGUI.subprocess.Popen", side_effect=self.fake_worker(replacement)):
                app.run()
            self.assertEqual(app.cases[0].result["payload_mass"], 15000)
            self.assertEqual(app.cases[0].request["dispersion"]["FirstStageIsp"], 1.05)
            self.assertFalse(app.cases[0].edited)
            self.assertIs(app.cases[1].result, other_result)
            self.assertEqual(len(first.axes[0].lines), 1)
            self.assertEqual(app.run_button["text"], "Recompute Case 1")

    def test_cancelled_recompute_preserves_existing_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            with patch("OptimizationGUI.subprocess.Popen", side_effect=self.fake_worker(self.results["EXP"])):
                app.run()
            previous = app.cases[0].result
            app.orbit_variables["apogee"].set("500")
            process = Mock(poll=Mock(return_value=None))
            with patch("OptimizationGUI.subprocess.Popen", return_value=process):
                app.run()
            app.select_case(1)
            self.assertEqual(app.selected_case, 0)
            self.assertEqual(len(app.figures["First stage"].axes[0].lines), 1)
            app.cancel()
            app.root.after_cancel(app.poll_id)
            process.poll.return_value = -15
            app.poll()
            self.assertIs(app.cases[0].result, previous)
            self.assertIn("previous result retained", app.case_status[0].get())
            self.assertIn("200 × 200 km", app.summary.get())

    def test_load_telemetry_picker_overlay_frame_visibility_and_clear(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flight.csv"
            path.write_text("time_s,altitude_km,speed_kmh,acceleration_g,altitude2_km,velocity2_kmh\n"
                            "10,1,360,2,100,7200\n20,3,720,3,110,7560\n")
            app = self.make_app(directory)
            result = deepcopy(self.results["EXP"])
            # The unsolved fixture can have a negative fairing-phase duration.
            # A successful worker result must have forward-running timestamps.
            for number in (2, 3):
                previous = result[f"t{number - 1}_vec"]
                count = np.asarray(result[f"t{number}_vec"]).size
                result[f"t{number}_vec"] = float(np.max(previous)) + np.arange(count) * 2.0
            with patch("OptimizationGUI.subprocess.Popen", side_effect=self.fake_worker(result)):
                app.run()
            saved_result = app.cases[0].result
            with patch("tkinter.filedialog.askopenfilename", return_value=str(path)) as picker:
                app.load_telemetry()
            picker.assert_called_once()
            self.assertEqual(app.telemetry.path, path)
            first = app.figures["First stage"].axes
            self.assertEqual(len(first[1].lines), 2)
            np.testing.assert_allclose(first[2].lines[-1].get_ydata(), [100, 200])
            self.assertEqual(len(first[5].lines), 2)
            self.assertEqual(first[5].lines[-1].get_label(), "Telemetry · derived")
            self.assertEqual(first[1].lines[-1].get_color(), app.telemetry_color)
            self.assertEqual(first[2].get_title(), "ECEF speed")
            np.testing.assert_allclose(first[2].lines[0].get_ydata(),
                                       np.linalg.norm(saved_result['x1'][2:4], axis=0))
            from TelemetryFrames import local_to_ecef_velocity
            state1 = saved_result['x1']
            ecef1 = local_to_ecef_velocity(np.vstack((state1[2], np.zeros_like(state1[2]), state1[3])),
                                           float(saved_result['LaunchAz']))
            np.testing.assert_allclose(app.figures['S1 details'].axes[3].lines[0].get_ydata(), ecef1[0])
            np.testing.assert_allclose(app.figures['S1 details'].axes[4].lines[0].get_ydata(), ecef1[2])
            self.assertEqual(app.figures['S1 details'].axes[3].get_title(), 'ECEF velocity X')
            self.assertNotIn(app.telemetry_color, [case.color for case in app.cases])
            acceleration_lines = {line.get_label(): line for line in app.figures["S1 details"].axes[1].lines}
            np.testing.assert_allclose(acceleration_lines["Telemetry · CSV"].get_ydata(), np.array([2, 3]) * 9.80665)
            self.assertNotIn("Telemetry · dv/dt (ECEF)", acceleration_lines)
            from TelemetryFrames import eci_to_ecef_velocity
            second_acceleration = app.figures["S2 propulsion"].axes[1]
            for curve, number in zip(second_acceleration.lines[:2], (2, 3)):
                t = np.asarray(saved_result[f"t{number}_vec"]).ravel()
                x = saved_result[f"x{number}"]
                speed = np.linalg.norm(eci_to_ecef_velocity(x[:3], x[3:6], t), axis=0)
                np.testing.assert_allclose(curve.get_ydata()[1:], np.diff(speed) / np.diff(t))
                self.assertIn("incl. gravity", curve.get_label())
            self.assertEqual(second_acceleration.get_title(), "Speed acceleration (ECEF, includes gravity)")
            np.testing.assert_allclose(app.figures["S2 propulsion"].axes[1].lines[-1].get_ydata(),
                                       [np.nan, 10], equal_nan=True)
            second = app.figures["Second stage"].axes[1]
            self.assertEqual(second.get_title(), "ECEF speed")
            state = saved_result["x2"]
            expected = np.linalg.norm(state[3:6] - np.cross([0, 0, 7.2921159e-5], state[:3].T).T, axis=0)
            np.testing.assert_allclose(second.lines[0].get_ydata(), expected)
            app.telemetry_shift_input.set("2.5")
            app.apply_telemetry_shift()
            np.testing.assert_allclose(app.figures["First stage"].axes[1].lines[-1].get_xdata(), [12.5, 22.5])
            app.telemetry_shift_input.set("nan")
            with patch("tkinter.messagebox.showerror") as error:
                app.apply_telemetry_shift()
            error.assert_called_once()
            self.assertEqual(app.telemetry_shift, 2.5)
            previous = app.telemetry
            path.write_text("time_s,unknown\n0,1\n")
            with patch("tkinter.filedialog.askopenfilename", return_value=str(path)), patch("tkinter.messagebox.showerror"):
                app.load_telemetry()
            self.assertIs(app.telemetry, previous)
            app.telemetry_visible.set(False)
            app.refresh_comparison()
            self.assertEqual(len(app.figures["First stage"].axes[1].lines), 1)
            self.assertEqual(app.figures["Second stage"].axes[1].get_title(), "Inertial velocity")
            self.assertEqual(app.figures['First stage'].axes[2].get_title(), 'Local velocity')
            self.assertEqual(app.figures['S1 details'].axes[3].get_title(), 'Local horizontal velocity')
            np.testing.assert_allclose(app.figures['S1 details'].axes[3].lines[0].get_ydata(), state1[2])
            np.testing.assert_allclose(app.figures['Second stage'].axes[1].lines[0].get_ydata(),
                                       np.linalg.norm(saved_result['x2'][3:6], axis=0))
            app.telemetry_visible.set(True)
            app.case_visible[0].set(False)
            app.refresh_comparison()
            self.assertEqual(len(app.figures["First stage"].axes[1].lines), 1)
            self.assertEqual(app.figures["First stage"].axes[1].lines[0].get_label(), "Telemetry")
            app.clear_telemetry()
            self.assertIsNone(app.telemetry)
            self.assertEqual(len(app.figures["First stage"].axes), 0)
            self.assertIs(app.cases[0].result, saved_result)

    def test_booster_heat_plot_respects_case_density_dispersion(self):
        nominal = self.results["ASDS"]
        denser = dict(nominal, dispersion=dict(nominal['dispersion'], AtmosphereDensity=4))
        figure = Figure()
        target = self.requests["ASDS"]["target_orbit"]
        draw_phase(figure, "Booster", nominal, target, color="blue", case_label="Nominal")
        draw_phase(figure, "Booster", denser, target, color="orange", case_label="Dense", append=True)
        self.assertEqual(len(figure.axes), 7)
        np.testing.assert_allclose(figure.axes[6].lines[1].get_ydata(),
                                   2 * figure.axes[6].lines[0].get_ydata())

    def test_sync_button_uses_selected_case_interpolation_and_absolute_shift(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            self.assertEqual(str(app.sync_button['state']), 'disabled')
            for index, speed in enumerate((5, 15)):
                app.select_case(index)
                result = dict(self.results['EXP'])
                result['x1'] = result['x1'].copy()
                result['x1'][2:4, 0] = [speed, 0]
                with patch('OptimizationGUI.subprocess.Popen', side_effect=self.fake_worker(result)):
                    app.run()
            path = Path(directory) / 'sync.csv'
            path.write_text('time_s,speed_mps,altitude_km,velocity2_kmh,altitude2_km\n'
                            '10,0,0,1000,100\n14,10,1,1100,101\n18,20,2,1200,102\n')
            with patch('tkinter.filedialog.askopenfilename', return_value=str(path)):
                app.load_telemetry()
            app.select_case(0)
            self.assertEqual(app.sync_button['text'], 'Sync to Case 1')
            self.assertEqual(str(app.sync_button['state']), 'normal')
            initial_time = float(app.cases[0].result['t1_vec'][0])
            original_time = app.telemetry.time.copy()
            original_case_time = app.cases[0].result['t1_vec'].copy()
            app.telemetry_shift_input.set('99')
            app.apply_telemetry_shift()
            app.sync_telemetry()
            self.assertAlmostEqual(app.telemetry_shift, initial_time - 12)
            np.testing.assert_allclose(app.figures['First stage'].axes[2].lines[-1].get_xdata(), original_time + initial_time - 12)
            np.testing.assert_allclose(app.figures['Second stage'].axes[1].lines[-1].get_xdata(), original_time + initial_time - 12)
            self.assertIn('Synced to Case 1', app.status.get())
            app.sync_telemetry()
            self.assertAlmostEqual(app.telemetry_shift, initial_time - 12)
            np.testing.assert_array_equal(app.telemetry.time, original_time)
            np.testing.assert_array_equal(app.cases[0].result['t1_vec'], original_case_time)
            app.select_case(1)
            app.sync_telemetry()
            self.assertAlmostEqual(app.telemetry_shift, initial_time - 16)
            self.assertIn('Synced to Case 2', app.status.get())
            app.telemetry_primary.set('Stage 2')
            with patch('tkinter.messagebox.showerror') as error:
                app.sync_telemetry()
            error.assert_called_once()
            self.assertAlmostEqual(app.telemetry_shift, initial_time - 16)
            app.select_case(2)
            self.assertEqual(str(app.sync_button['state']), 'disabled')
            app.clear_telemetry()
            app.select_case(0)
            self.assertEqual(str(app.sync_button['state']), 'disabled')

    def test_gui_cancel_keeps_window_responsive_and_restores_run(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory)
            process = Mock(poll=Mock(return_value=None))
            with patch("OptimizationGUI.subprocess.Popen", return_value=process):
                app.run()
            self.assertEqual(str(app.run_button["state"]), "disabled")
            app.root.update()
            app.cancel()
            process.terminate.assert_called_once()
            app.root.after_cancel(app.poll_id)
            process.poll.return_value = -15
            app.poll()
            self.assertIsNone(app.process)
            self.assertEqual(str(app.run_button["state"]), "normal")
            self.assertIn("Cancelled", app.status.get())


if __name__ == "__main__":
    unittest.main()
