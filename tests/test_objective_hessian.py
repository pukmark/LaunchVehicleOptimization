import unittest

import casadi as ca
import numpy as np

from ActiveSetSensitivity import first_order_sensitivity, kkt_sensitivity, second_order_sensitivity


class ObjectiveHessianTests(unittest.TestCase):
    def test_nonlinear_bound_and_optimizer_response(self):
        opti = ca.Opti()
        a = opti.parameter()
        b = opti.parameter()
        x = opti.variable()
        y = opti.variable()
        opti.set_value(a, 2)
        opti.set_value(b, 1)
        opti.subject_to(opti.bounded(a**2, x, ca.inf))
        opti.minimize((x - b)**2 + (y - a*b)**2 + a*b)
        opti.solver('ipopt', {'print_time': False}, {'print_level': 0, 'tol': 1e-12})
        solution = opti.solve()
        theta = ca.vertcat(a, b)
        names = ['a', 'b']
        report = second_order_sensitivity(
            opti, solution, theta, names, {'y': y})
        first_order = first_order_sensitivity(opti, solution, theta, names)

        # Locally, the optimum is x = a² and y = ab.
        np.testing.assert_allclose(report['dJ'], [25, -4], atol=1e-8)
        np.testing.assert_allclose(report['dJ'], first_order['dJ'], atol=1e-8)
        np.testing.assert_allclose(report['d2J'], [[44, -7], [-7, 2]], atol=1e-8)
        np.testing.assert_allclose(report['outputs']['y'], [1, 2], atol=1e-8)
        dx, dmu, rows = kkt_sensitivity(opti, solution, a)
        np.testing.assert_allclose(dx, [[4], [1]], atol=1e-8)
        np.testing.assert_allclose(dmu, [[-8]], atol=1e-8)
        np.testing.assert_array_equal(rows, [0])
