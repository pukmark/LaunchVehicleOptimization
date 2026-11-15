"""Active-set derivatives with parameters kept out of the decision vector."""
import unittest

import casadi as ca
import numpy as np

from Atmosphere_Type import AtmosphereType
from KKTSensitivity import active_set_sensitivity
from LV_Optimization_Type import _KKTParameters
from LV_Type_scaled import DispesrionFactorsType, LaunchVehicle_ECI, VLType, BoosterLaunchVehicle_2D


class ActiveSetSensitivityTests(unittest.TestCase):
    def test_parameter_derivatives_match_the_explicit_slopes(self):
        opti = ca.Opti()
        isp = opti.parameter()
        dry = opti.parameter()
        opti.set_value(isp, 1.0)
        opti.set_value(dry, 0.0)
        payload = opti.variable()
        opti.minimize(-payload)
        opti.subject_to(payload <= 10000 + 250 * (isp - 1.0) - 2 * dry)
        opti.set_initial(payload, 10000)
        opti.solver('ipopt', {'print_time': 0, 'ipopt': {
            'print_level': 0, 'tol': 1e-12, 'nlp_scaling_max_gradient': 10}})
        solution = opti.solve()
        report = active_set_sensitivity(
            opti, solution, ca.vertcat(isp, dry), ['isp', 'dry'], {'payload': payload})
        np.testing.assert_allclose(report['dJ'], [-250, 2], atol=1e-6)
        np.testing.assert_allclose(report['dJ_envelope'], report['dJ'], atol=1e-6)
        np.testing.assert_allclose(report['outputs']['payload'], [250, -2], atol=1e-6)
        self.assertEqual(report['active_inequalities'], 1)
        self.assertLess(report['linear_residual'], 1e-8)

    def test_booster_parameters_reproduce_and_scale_the_nominal_step(self):
        model = BoosterLaunchVehicle_2D(AtmosphereType(), 1, DispesrionFactorsType(), N=2)
        state = np.array(model.scale_x([0, 10000, 200, 100, 400000])).reshape(-1)
        control = [0.8, 0.1]
        nominal = np.array(model.dynamics_kp1(state, control, 0.2)).reshape(-1)
        parametric = np.array(model.dynamics_kp1_p(state, control, 0.2, [1, 1, 1, 1])).reshape(-1)
        np.testing.assert_allclose(parametric, nominal, rtol=1e-12, atol=1e-12)
        thrust = np.array(model.dynamics_kp1_p(state, control, 0.2, [1, 1, 1.2, 1])).reshape(-1)
        self.assertLess(thrust[-1], nominal[-1])
        pressure = float(model.dynamic_pressure_p(state, [2, 1, 1, 1]))
        self.assertAlmostEqual(pressure, 2 * float(model.dynamic_pressure_fun(state)))

    def test_second_stage_parameter_scales_thrust_and_launch_altitude_changes_velocity(self):
        model = LaunchVehicle_ECI(DispesrionFactorsType(), 1, N=[2, 2])
        state = np.array([0.7, -0.2, 0.4, 0.3, -0.1, 0.2, 1.2])
        control = np.array([0.4, -0.2, 0.1])
        nominal = np.array(model.dynamics_kp1(state, control, 0.15)).reshape(-1)
        parametric = np.array(model.dynamics_kp1_p(
            state, control, 0.15, model.SecondStage_Vac_Isp, 1)).reshape(-1)
        np.testing.assert_allclose(parametric, nominal, rtol=1e-12, atol=1e-12)
        scaled = np.array(model.dynamics_kp1_p(
            state, control, 0.15, model.SecondStage_Vac_Isp, 1.25)).reshape(-1)
        self.assertLess(scaled[-1], nominal[-1])
        position = [1000, 0, 20000]
        velocity = [100, 20, 400]
        _, bound = model.local_to_eci_func(position, velocity, 0.4)
        _, same = model.local_to_eci_p(position, velocity, 0.4, model.LaunchAltitude)
        _, higher = model.local_to_eci_p(position, velocity, 0.4, model.LaunchAltitude + 2000)
        np.testing.assert_allclose(np.array(same).reshape(-1), np.array(bound).reshape(-1), rtol=1e-12, atol=1e-9)
        self.assertGreater(abs(float(ca.norm_2(higher - same))), 1e-3)

    def test_partition_rates_match_the_dispersion_map(self):
        base = _dispersed(DispesrionFactorsType(FirstStage_EmptyMass=80, FirstStage_PropMass=50,
                                                StagePartitionDelta=0.01))
        rates = _KKTParameters.partition_rates(base, base_dispersion())
        step = 1e-5
        plus = _dispersed(DispesrionFactorsType(FirstStage_EmptyMass=80, FirstStage_PropMass=50,
                                                StagePartitionDelta=0.01 + step))
        minus = _dispersed(DispesrionFactorsType(FirstStage_EmptyMass=80, FirstStage_PropMass=50,
                                                 StagePartitionDelta=0.01 - step))
        for channel, value in rates.items():
            finite = (_mass(plus, channel) - _mass(minus, channel)) / (2 * step)
            self.assertAlmostEqual(value, finite, delta=1e-4 * max(1.0, abs(finite)))


def base_dispersion():
    return DispesrionFactorsType(FirstStage_EmptyMass=80, FirstStage_PropMass=50, StagePartitionDelta=0.01)


def _dispersed(dispersion):
    model = VLType()
    model.ApplyVehicleConfiguration(1)
    model.ApplyScenarioDispersionToLV(dispersion)
    return model


def _mass(model, channel):
    return {'stack': model.LV_total_mass, 'second_full': model.SecondStage_FullMass,
            'second_empty': model.SecondStage_EmptyMass,
            'first_empty': model.EmptyFirstStageMass}[channel]


if __name__ == '__main__':
    unittest.main()
