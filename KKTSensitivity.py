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
    multiplier = ca.MX.sym('lam', constraints.numel())
    lagrangian = objective + ca.dot(multiplier, constraints)
    hessian, gradient = ca.hessian(lagrangian, decision)
    pieces = [hessian, ca.jacobian(gradient, theta), ca.jacobian(constraints, decision),
              ca.jacobian(constraints, theta), ca.jacobian(objective, decision),
              ca.jacobian(objective, theta), gradient]
    output_names = list((outputs or {}).keys())
    for name in output_names:
        expression = outputs[name]
        pieces.extend((ca.jacobian(expression, decision), ca.jacobian(expression, theta)))
    evaluate = ca.Function('kkt_pieces', [decision, multiplier, theta], pieces)

    x_value = _column(solution.value(decision))
    lam_g = _column(solution.value(opti.lam_g))
    # This Opti build puts every bound in g. Variable-bound multipliers are not
    # exposed, and the transcription does not set lbx/ubx.
    lam_x = np.zeros(x_value.size)
    theta_value = _column(solution.value(theta))
    state_count, parameter_count = x_value.size, len(names)
    values = evaluate(x_value, lam_g, theta_value)
    cursor = 0

    def take():
        nonlocal cursor
        block = values[cursor]
        cursor += 1
        return block

    hessian_value = _csc(take())
    mixed = np.array(take(), dtype=float).reshape(state_count, parameter_count)
    constraint_jacobian = _csc(take())
    constraint_parameter = np.array(take(), dtype=float).reshape(lam_g.size, parameter_count)
    objective_state = np.array(take(), dtype=float).reshape(1, state_count)
    objective_parameter = np.array(take(), dtype=float).reshape(1, parameter_count)
    stationarity = np.array(take(), dtype=float).reshape(-1) + lam_x
    output_state, output_parameter = [], []
    for _ in output_names:
        output_state.append(np.array(take(), dtype=float).reshape(1, -1))
        output_parameter.append(np.array(take(), dtype=float).reshape(1, -1))

    g_value = _column(solution.value(constraints))
    lower = _column(solution.value(opti.lbg))
    upper = _column(solution.value(opti.ubg))
    lower_parameter = _parameter_jacobian(opti.lbg, theta, theta_value, lam_g.size, parameter_count)
    upper_parameter = _parameter_jacobian(opti.ubg, theta, theta_value, lam_g.size, parameter_count)
    equality = np.isfinite(lower) & np.isfinite(upper) & (np.abs(upper - lower) <= 1e-10)
    upper_slack = np.where(np.isfinite(upper), upper - g_value, np.inf)
    lower_slack = np.where(np.isfinite(lower), g_value - lower, np.inf)
    slack = np.minimum(upper_slack, lower_slack)
    strong = (~equality) & (np.abs(lam_g) >= lam_tol) & (slack <= bound_tol)
    weak = (~equality) & (np.abs(lam_g) < lam_tol) & (slack <= bound_tol)
    active = np.flatnonzero(equality | strong)
    use_lower = equality | (lower_slack <= upper_slack)
    bound_parameter = np.where(use_lower[:, None], lower_parameter, upper_parameter)

    jacobian = constraint_jacobian[active, :]
    parameter_jacobian = (constraint_parameter - bound_parameter)[active, :]

    kkt = sparse.bmat(
        [[hessian_value, jacobian.T], [jacobian, sparse.csc_matrix((jacobian.shape[0], jacobian.shape[0]))]],
        format='csc')
    rhs = -np.vstack([mixed, parameter_jacobian])
    solution_columns = []
    factorization = splu(kkt)
    for column in range(rhs.shape[1]):
        solution_columns.append(factorization.solve(np.ascontiguousarray(rhs[:, column])))
    primal_dual = np.column_stack(solution_columns)
    residual = kkt @ primal_dual - rhs
    scale = max(1.0, float(np.max(np.abs(rhs))))
    dz = primal_dual[:x_value.size, :]
    chain = objective_state @ dz + objective_parameter
    envelope = lam_g.reshape(1, -1) @ (constraint_parameter - bound_parameter) + objective_parameter

    report = {
        'names': names,
        'nominal': [float(value) for value in theta_value],
        'dJ': [float(value) for value in chain.reshape(-1)],
        'dJ_envelope': [float(value) for value in envelope.reshape(-1)],
        'outputs': {},
        'active_equalities': int(np.count_nonzero(equality)),
        'active_inequalities': int(np.count_nonzero(strong)),
        'weakly_active': int(np.count_nonzero(weak)),
        'stationarity_residual': float(np.linalg.norm(stationarity)),
        'linear_residual': float(np.max(np.abs(residual)) / scale),
        'lam_tol': lam_tol,
        'bound_tol': bound_tol,
    }
    for name, state_row, parameter_row in zip(output_names, output_state, output_parameter):
        derivative = state_row @ dz + parameter_row
        report['outputs'][name] = [float(value) for value in derivative.reshape(-1)]
    return report


def _parameter_jacobian(expression, theta, theta_value, rows, columns):
    if not isinstance(expression, (ca.MX, ca.SX)) or not ca.depends_on(expression, theta):
        return np.zeros((rows, columns))
    derivative = ca.Function('bound_parameter', [theta], [ca.jacobian(expression, theta)])
    return np.array(derivative(theta_value), dtype=float).reshape(rows, columns)


def _column(value):
    return np.array(value, dtype=float).reshape(-1)


def _csc(matrix):
    if hasattr(matrix, 'sparse'):
        return matrix.sparse().tocsc()
    return sparse.csc_matrix(np.array(matrix, dtype=float))
