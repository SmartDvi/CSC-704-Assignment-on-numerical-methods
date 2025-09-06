# numerical_methods/nonlinear_system.py
import numpy as np

def solve_nonlinear_system(functions, initial_guess, tol=1e-6, max_iter=100):
    """
    Solve a system of nonlinear equations using Newton's method.
    
    Parameters:
    functions: list of functions - The system of equations [f1(x,y), f2(x,y)]
    initial_guess: list - Initial guess [x0, y0]
    tol: float - Tolerance for convergence
    max_iter: int - Maximum number of iterations
    
    Returns:
    solution: array - The solution vector
    iterations: int - Number of iterations performed
    history: list - History of solution vectors
    """
    history = [np.array(initial_guess)]
    x = np.array(initial_guess, dtype=float)
    
    for i in range(max_iter):
        # Evaluate functions at current point
        f_val = np.array([f(x[0], x[1]) for f in functions])
        
        # Compute Jacobian matrix numerically
        jacobian = np.zeros((2, 2))
        h = 1e-6
        
        for j in range(2):
            x_plus = x.copy()
            x_plus[j] += h
            f_plus = np.array([f(x_plus[0], x_plus[1]) for f in functions])
            
            x_minus = x.copy()
            x_minus[j] -= h
            f_minus = np.array([f(x_minus[0], x_minus[1]) for f in functions])
            
            jacobian[:, j] = (f_plus - f_minus) / (2 * h)
        
        # Solve linear system J * dx = -f
        try:
            dx = np.linalg.solve(jacobian, -f_val)
        except np.linalg.LinAlgError:
            raise ValueError("Jacobian matrix is singular")
        
        x_new = x + dx
        history.append(x_new.copy())
        
        if np.linalg.norm(dx) < tol:
            return x_new, i+1, history
        
        x = x_new
    
    raise ValueError("System solution did not converge")