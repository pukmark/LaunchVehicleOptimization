"""Active-set sensitivity of a solved CasADi Opti problem.

θ stays a parameter. At the nominal solution the equalities and the strongly
active inequalities are collected into h(z, θ) = 0, and the differentiated
KKT system

    [ L_zz   h_z^T ] [ dz*/dθ ] = - [ L_zθ ]
    [ h_z    0     ] [ dλ*/dθ ]     [ h_θ  ]

is solved for the primal and multiplier derivatives. L = J + λ^T g uses
IPOPT's multipliers. The objective may depend on θ explicitly, so

    dJ*/dθ = J_θ + J_z dz*/dθ.

An inequality is strongly active when its multiplier exceeds ``lam_tol`` and
its slack is within ``bound_tol``. A bound that is active with a negligible
multiplier is left out: the fixed-active-set derivative is directional there.
"""
import numpy as np
import casadi as ca
from scipy import sparse
from scipy.sparse.linalg import splu


def active_set_sensitivity(opti, solution, theta, names, outputs=None,
                           lam_tol=1e-5, bound_tol=1e-4):
    names = list(names)
    theta = ca.vec(theta)
    if theta.numel() != len(names):
        raise ValueError('theta and names must have the same length.')
    if not names:
        raise ValueError('Select at least one parameter.')

    decision = opti.x
    constraints = opti.g
    objective = opti.f
    x_value = _column(solution.value(decision))
    lam_g = _column(solution.value(opti.lam_g))
    theta_value = _column(solution.value(theta))
    state_count, parameter_count = x_value.size, len(names)
    blocks = _evaluate_derivatives(
        decision, constraints, objective, theta, outputs or {},
        x_value, lam_g, theta_value)

    hessian_value = _csc(blocks['hessian'])
    mixed = _matrix(blocks['lagrangian_state_parameter'], state_count, parameter_count)
    constraint_jacobian = _csc(blocks['constraint_state'])
    constraint_parameter = _matrix(
        blocks['constraint_parameter'], lam_g.size, parameter_count)
    objective_state = _matrix(blocks['objective_state'], 1, state_count)
    objective_parameter = _matrix(blocks['objective_parameter'], 1, parameter_count)
    # This transcription puts bounds in g, so no separate variable-bound
    # multiplier contributes to stationarity.
    stationarity = _column(blocks['stationarity'])

    g_value = _column(solution.value(constraints))
    lower = _column(solution.value(opti.lbg))
    upper = _column(solution.value(opti.ubg))
    lower_parameter = _parameter_jacobian(opti.lbg, theta, theta_value, lam_g.size, parameter_count)
    upper_parameter = _parameter_jacobian(opti.ubg, theta, theta_value, lam_g.size, parameter_count)
    active_set = _select_active_constraints(
        g_value, lower, upper, lam_g, lower_parameter, upper_parameter,
        lam_tol, bound_tol)
    bound_parameter = active_set['bound_parameter']

    active = active_set['indices']
    jacobian = constraint_jacobian[active, :]
    parameter_jacobian = (constraint_parameter - bound_parameter)[active, :]

    dz, linear_residual = _solve_sensitivity_system(
        hessian_value, jacobian, mixed, parameter_jacobian, state_count)
    chain = objective_state @ dz + objective_parameter
    envelope = lam_g.reshape(1, -1) @ (constraint_parameter - bound_parameter) + objective_parameter

    report = {
        'names': names,
        'nominal': [float(value) for value in theta_value],
        'dJ': [float(value) for value in chain.reshape(-1)],
        'dJ_envelope': [float(value) for value in envelope.reshape(-1)],
        'outputs': {},
        'active_equalities': int(np.count_nonzero(active_set['equality'])),
        'active_inequalities': int(np.count_nonzero(active_set['strong'])),
        'weakly_active': int(np.count_nonzero(active_set['weak'])),
        'stationarity_residual': float(np.linalg.norm(stationarity)),
        'linear_residual': linear_residual,
        'lam_tol': lam_tol,
        'bound_tol': bound_tol,
    }
    for name in outputs or {}:
        state_row = _matrix(blocks[('output_state', name)], 1, state_count)
        parameter_row = _matrix(blocks[('output_parameter', name)], 1, parameter_count)
        derivative = state_row @ dz + parameter_row
        report['outputs'][name] = [float(value) for value in derivative.reshape(-1)]
    return report


def _evaluate_derivatives(decision, constraints, objective, theta, outputs,
                          x_value, multiplier_value, theta_value):
    """Evaluate named derivative blocks at the nominal KKT point."""
    multiplier = ca.MX.sym('lam', constraints.numel())
    lagrangian = objective + ca.dot(multiplier, constraints)
    hessian, stationarity = ca.hessian(lagrangian, decision)
    expressions = [
        ('hessian', hessian),
        ('lagrangian_state_parameter', ca.jacobian(stationarity, theta)),
        ('constraint_state', ca.jacobian(constraints, decision)),
        ('constraint_parameter', ca.jacobian(constraints, theta)),
        ('objective_state', ca.jacobian(objective, decision)),
        ('objective_parameter', ca.jacobian(objective, theta)),
        ('stationarity', stationarity),
    ]
    for name, expression in outputs.items():
        expressions.extend([
            (('output_state', name), ca.jacobian(expression, decision)),
            (('output_parameter', name), ca.jacobian(expression, theta)),
        ])
    evaluate = ca.Function(
        'active_set_derivatives', [decision, multiplier, theta],
        [expression for _, expression in expressions])
    values = evaluate(x_value, multiplier_value, theta_value)
    return {key: value for (key, _), value in zip(expressions, values)}


def _select_active_constraints(g_value, lower, upper, multipliers,
                               lower_parameter, upper_parameter,
                               lam_tol, bound_tol):
    """Classify constraints and select the derivative of the active bound."""
    equality = np.isfinite(lower) & np.isfinite(upper) & (np.abs(upper - lower) <= 1e-10)
    upper_slack = np.where(np.isfinite(upper), upper - g_value, np.inf)
    lower_slack = np.where(np.isfinite(lower), g_value - lower, np.inf)
    slack = np.minimum(upper_slack, lower_slack)
    strong = (~equality) & (np.abs(multipliers) >= lam_tol) & (slack <= bound_tol)
    weak = (~equality) & (np.abs(multipliers) < lam_tol) & (slack <= bound_tol)
    use_lower = equality | (lower_slack <= upper_slack)
    return {
        'equality': equality,
        'strong': strong,
        'weak': weak,
        'indices': np.flatnonzero(equality | strong),
        'bound_parameter': np.where(use_lower[:, None], lower_parameter, upper_parameter),
    }


def _solve_sensitivity_system(hessian, constraint_jacobian, mixed,
                              constraint_parameter, state_count):
    """Solve one differentiated KKT system for all parameter columns."""
    constraint_count = constraint_jacobian.shape[0]
    system = sparse.bmat(
        [[hessian, constraint_jacobian.T],
         [constraint_jacobian, sparse.csc_matrix((constraint_count, constraint_count))]],
        format='csc')
    rhs = -np.vstack([mixed, constraint_parameter])
    factorization = splu(system)
    columns = [factorization.solve(np.ascontiguousarray(rhs[:, column]))
               for column in range(rhs.shape[1])]
    primal_dual = np.column_stack(columns)
    residual = system @ primal_dual - rhs
    scale = max(1.0, float(np.max(np.abs(rhs))))
    return primal_dual[:state_count, :], float(np.max(np.abs(residual)) / scale)


def _parameter_jacobian(expression, theta, theta_value, rows, columns):
    if not isinstance(expression, (ca.MX, ca.SX)) or not ca.depends_on(expression, theta):
        return np.zeros((rows, columns))
    derivative = ca.Function('bound_parameter', [theta], [ca.jacobian(expression, theta)])
    return np.array(derivative(theta_value), dtype=float).reshape(rows, columns)


def _column(value):
    return np.array(value, dtype=float).reshape(-1)


def _matrix(value, rows, columns):
    return np.array(value, dtype=float).reshape(rows, columns)


def _csc(matrix):
    if hasattr(matrix, 'sparse'):
        return matrix.sparse().tocsc()
    return sparse.csc_matrix(np.array(matrix, dtype=float))
