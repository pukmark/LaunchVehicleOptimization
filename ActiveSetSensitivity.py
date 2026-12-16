"""Active-set sensitivity of a solved CasADi Opti problem.

θ stays a parameter. At the nominal solution the equalities and the strongly
active inequalities are collected into h(z, θ) = 0, and the differentiated
KKT system

    [ L_zz   h_z^T ] [ dz*/dθ ] = - [ L_zθ ]
    [ h_z    0     ] [ dλ*/dθ ]     [ h_θ  ]

is solved for the primal and multiplier derivatives. With IPOPT's signed
multipliers and the corresponding bounds b, L = J + λ^T (g - b). The
optimized objective gradient is evaluated by the envelope theorem:

    dJ*/dθ = L_θ.

An inequality is strongly active when its multiplier exceeds ``lam_tol`` and
its slack is within ``bound_tol``. A bound that is active with a negligible
multiplier is left out: the fixed-active-set derivative is directional there.
"""
import numpy as np
import casadi as ca
from scipy import sparse
from scipy.sparse.linalg import splu


def first_order_sensitivity(opti, solution, theta, names):
    """Differentiate the optimized objective at a solved KKT point."""
    names = list(names)
    theta = ca.vec(theta)

    lagrangian = _lagrangian(opti, solution)
    derivative = ca.jacobian(lagrangian, theta)

    return {
        'names': names,
        'nominal': _column(solution.value(theta)).tolist(),
        'dJ': _column(solution.value(derivative)).tolist(),
    }

def _lagrangian(opti, solution):
    multipliers = _column(solution.value(opti.lam_g))
    lagrangian = opti.f + ca.dot(opti.lam_g, opti.g)

    # F.: IPOPT handles natively l_b <= g <= u_b without recasting it as ğ <= 0
    # A unique multiplier is given for that constraint. Therefore, we need to reconstruct the
    # contribution of lambda * b, where b is either u_b for lambda>0 or l_b for lambda<0
    # (!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!)
    if multipliers.size:
        lower = _column(solution.value(opti.lbg))
        upper = _column(solution.value(opti.ubg))
        for bound, indices in (
            (opti.lbg, np.flatnonzero((multipliers < 0) & np.isfinite(lower))),
            (opti.ubg, np.flatnonzero((multipliers > 0) & np.isfinite(upper))),
        ):
            if indices.size:
                rows = indices.tolist()
                lagrangian -= ca.dot(opti.lam_g[rows], bound[rows])

    return lagrangian


def second_order_sensitivity(opti, solution, theta, names, outputs=None,
                             *, lam_tol=1e-5, bound_tol=1e-4):
    """Return the objective gradient and Hessian for a fixed active set."""
    return kkt_sensitivity(opti, solution, theta, list(names), outputs,
                           lam_tol=lam_tol, bound_tol=bound_tol)


def kkt_sensitivity(opti, solution, theta, names=None, outputs=None,
                    *, lam_tol=1e-5, bound_tol=1e-4):
    """Return dx/dtheta, dmu/dtheta, and active rows. With names, return the Hessian report."""
    theta = ca.vec(theta)
    parameter_count = theta.numel()
    if not parameter_count:
        raise ValueError('Select at least one parameter.')
    if names is not None and parameter_count != len(names):
        raise ValueError('theta and names must have the same length.')

    decision = opti.x
    constraints = opti.g
    objective = opti.f
    x_value = _column(solution.value(decision))
    lam_g = _column(solution.value(opti.lam_g))
    state_count = x_value.size
    blocks = _evaluate_derivatives(
        decision, constraints, objective, theta, outputs or {},
        x_value, lam_g, opti.p, _column(solution.value(opti.p)))

    hessian_value = _csc(blocks['hessian'])
    mixed = _matrix(blocks['lagrangian_state_parameter'], state_count, parameter_count)
    constraint_jacobian = _csc(blocks['constraint_state'])
    constraint_parameter = _matrix(
        blocks['constraint_parameter'], lam_g.size, parameter_count)
    # This transcription puts bounds in g, so no separate variable-bound
    # multiplier contributes to stationarity.
    stationarity = _column(blocks['stationarity'])

    g_value = _column(solution.value(constraints))
    lower = _column(solution.value(opti.lbg))
    upper = _column(solution.value(opti.ubg))
    lower_parameter = _parameter_jacobian(opti.lbg, theta, solution, lam_g.size, parameter_count)
    upper_parameter = _parameter_jacobian(opti.ubg, theta, solution, lam_g.size, parameter_count)
    active_set = _select_active_constraints(
        g_value, lower, upper, lam_g, lower_parameter, upper_parameter,
        lam_tol, bound_tol)
    bound_parameter = active_set['bound_parameter']

    active = active_set['indices']
    jacobian = constraint_jacobian[active, :]
    parameter_jacobian = (constraint_parameter - bound_parameter)[active, :]

    dz, dlam, linear_residual = _solve_sensitivity_system(
        hessian_value, jacobian, mixed, parameter_jacobian, state_count)
    if names is None:
        return dz, dlam, active
    report = {
        'names': names,
        'nominal': _column(solution.value(theta)).tolist(),
        'outputs': {},
        'active_equalities': int(np.count_nonzero(active_set['equality'])),
        'active_inequalities': int(np.count_nonzero(active_set['strong'])),
        'weakly_active': int(np.count_nonzero(active_set['weak'])),
        'stationarity_residual': float(np.linalg.norm(stationarity)),
        'linear_residual': linear_residual,
        'lam_tol': lam_tol,
        'bound_tol': bound_tol,
    }
    lagrangian = _lagrangian(opti, solution)
    curvature, gradient = ca.hessian(lagrangian, theta)
    direct = _matrix(solution.value(curvature), parameter_count, parameter_count)
    derivative_completion = mixed.T @ dz + parameter_jacobian.T @ dlam

    asymmetry = np.linalg.norm(derivative_completion - derivative_completion.T, ord="fro")
    scale = max(1.0, np.linalg.norm(derivative_completion, ord="fro"))

    if not np.isfinite(asymmetry) or asymmetry > 1e-8 * scale:
        raise ValueError(
            f"Hessian asymmetry ({asymmetry / scale:.2e}): "
            "check KKT conditioning and numerical accuracy."
        )

    hessian = direct + (derivative_completion + derivative_completion.T) / 2
    report['dJ'] = _column(solution.value(gradient)).tolist()
    report['d2J'] = hessian.tolist()
    for name in outputs or {}:
        state_row = _matrix(blocks[('output_state', name)], 1, state_count)
        parameter_row = _matrix(blocks[('output_parameter', name)], 1, parameter_count)
        derivative = state_row @ dz + parameter_row
        report['outputs'][name] = [float(value) for value in derivative.reshape(-1)]
    return report


def _evaluate_derivatives(decision, constraints, objective, theta, outputs,
                          x_value, multiplier_value, parameters, parameter_values):
    """Evaluate named derivative blocks at the nominal KKT point."""
    multiplier = ca.MX.sym('lam', constraints.numel())
    lagrangian = objective + ca.dot(multiplier, constraints)
    hessian, stationarity = ca.hessian(lagrangian, decision)
    expressions = [
        ('hessian', hessian),
        ('lagrangian_state_parameter', ca.jacobian(stationarity, theta)),
        ('constraint_state', ca.jacobian(constraints, decision)),
        ('constraint_parameter', ca.jacobian(constraints, theta)),
        ('stationarity', stationarity),
    ]
    for name, expression in outputs.items():
        expressions.extend([
            (('output_state', name), ca.jacobian(expression, decision)),
            (('output_parameter', name), ca.jacobian(expression, theta)),
        ])
    evaluate = ca.Function(
        'active_set_derivatives', [decision, multiplier, parameters],
        [expression for _, expression in expressions])
    values = evaluate(x_value, multiplier_value, parameter_values)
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
    primal_dual = splu(system).solve(rhs)
    residual = system @ primal_dual - rhs
    scale = max(1.0, float(np.max(np.abs(rhs))))
    return (primal_dual[:state_count, :], primal_dual[state_count:, :],
            float(np.max(np.abs(residual)) / scale))


def _parameter_jacobian(expression, theta, solution, rows, columns):
    if not isinstance(expression, (ca.MX, ca.SX)) or not ca.depends_on(expression, theta):
        return np.zeros((rows, columns))

    return _matrix(solution.value(ca.jacobian(expression, theta)), rows, columns)


def _column(value):
    return _matrix(value, -1, 1).ravel()


def _matrix(value, rows, columns):
    if sparse.issparse(value):
        value = value.toarray()
    return np.array(value, dtype=float).reshape(rows, columns)


def _csc(matrix):
    if hasattr(matrix, 'sparse'):
        return matrix.sparse().tocsc()
    return sparse.csc_matrix(np.array(matrix, dtype=float))
