# numerical_methods/optimization.py
import numpy as np

def gradient_descent(f, x0, lr=0.01, tol=1e-6, max_iter=1000):
    """
    Gradient descent for unconstrained optimization.
    
    Parameters:
    f: function - The function to minimize
    x0: float - Initial guess
    lr: float - Learning rate
    tol: float - Tolerance for convergence
    max_iter: int - Maximum number of iterations
    
    Returns:
    x_min: float - The estimated minimum
    f_min: float - The function value at minimum
    history: list - History of x values
    """
    history = [x0]
    x = x0
    
    for i in range(max_iter):
        # Numerical gradient
        h = 1e-6
        grad = (f(x + h) - f(x - h)) / (2 * h)
        
        x_new = x - lr * grad
        history.append(x_new)
        
        if abs(x_new - x) < tol:
            return x_new, f(x_new), history
        
        x = x_new
    
    raise ValueError("Gradient descent did not converge")

def unconstrained_optimization(f, x0, method='gradient_descent', **kwargs):
    """
    General unconstrained optimization function.
    
    Parameters:
    f: function - The function to minimize
    x0: float - Initial guess
    method: str - Optimization method ('gradient_descent', 'newton', 'bfgs')
    **kwargs: Additional method-specific parameters
    
    Returns:
    x_min: float - The estimated minimum
    f_min: float - The function value at minimum
    history: list - History of x values
    """
    if method == 'gradient_descent':
        lr = kwargs.get('lr', 0.01)
        return gradient_descent(f, x0, lr, kwargs.get('tol', 1e-6), kwargs.get('max_iter', 1000))
    elif method == 'newton':
        # Newton's method for optimization (uses second derivative)
        return newton_optimization(f, x0, kwargs.get('tol', 1e-6), kwargs.get('max_iter', 100))
    else:
        # BFGS quasi-Newton method
        return bfgs_optimization(f, x0, kwargs.get('tol', 1e-6), kwargs.get('max_iter', 100))

# Additional optimization methods would be implemented here